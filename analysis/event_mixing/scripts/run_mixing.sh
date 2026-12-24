#!/bin/bash
# =============================================================================
# run_mixing.sh (analysis/event_mixing)
# Wrapper HTCondor para o event mixing (Z-only x dijet-only -> HepMC misto)
# usando job_package.tar.gz e config/cern.env.
#
# Uso:
#   run_mixing.sh <z_eos_path> <dijet_eos_paths_semicolon_sep> <process_id> <cluster_id>
# =============================================================================
set -e

Z_PATH="$1"
DIJET_PATHS_STR="$2"
PROCESS_ID="$3"
CLUSTER_ID="$4"

if [ -z "$Z_PATH" ] || [ -z "$DIJET_PATHS_STR" ] || [ -z "$PROCESS_ID" ] || [ -z "$CLUSTER_ID" ]; then
    echo "ERRO: argumentos faltando"
    echo "Uso: $0 <z_eos_path> <dijet_eos_paths_semicolon_sep> <process_id> <cluster_id>"
    exit 1
fi

MIX_K=${MIX_K:-3}
MIX_N=${MIX_N:-1}
MIX_PTZMAX=${MIX_PTZMAX-}
MIX_PRE_PT=${MIX_PRE_PT:-0}
MIX_PRE_NJ=${MIX_PRE_NJ:-0}
MIX_SIGMA_EFF=${MIX_SIGMA_EFF:-}
MIX_Z_VETO_MODE=${MIX_Z_VETO_MODE:-charged}
MIX_Z_VETO_PT=${MIX_Z_VETO_PT:-20.0}
MIX_Z_VETO_R=${MIX_Z_VETO_R:-0.5}
MIX_Z_VETO_ETA=${MIX_Z_VETO_ETA:-2.0}
MIX_MU_JET_DR=${MIX_MU_JET_DR:-0.5}

SEED=$(( (CLUSTER_ID * 100003 + PROCESS_ID * 7919) % 899999999 + 1 ))

echo "===== EVENT MIXING WORKER START ====="
echo "Z path       : $Z_PATH"
echo "Dijet paths  : $DIJET_PATHS_STR"
echo "Seed         : $SEED"
echo "Process ID   : $PROCESS_ID"
echo "Cluster ID   : $CLUSTER_ID"
echo "Opcoes       : K=$MIX_K N=$MIX_N ptZmax=${MIX_PTZMAX:-none} pre=${MIX_PRE_PT}/${MIX_PRE_NJ} sigma_eff=${MIX_SIGMA_EFF:-none}"
date

if [ -f "worker_bootstrap.sh" ]; then
    # shellcheck disable=SC1091
    source "worker_bootstrap.sh"
elif [ -f "batch/scripts/worker_bootstrap.sh" ]; then
    # shellcheck disable=SC1091
    source "batch/scripts/worker_bootstrap.sh"
fi

python3 -c "import numpy, pyhepmc, fastjet; print('imports OK')"

EOS_OUT_BASE="${MIX_EOS_OUT_BASE:-${EOS_BASE}/Data/MC_MPI/Pythia8/mixing/Mixed}"
EOS_OUT_BASE="${EOS_OUT_BASE%/}"

echo "--- Copiando inputs do EOS ---"
Z_LOCAL="z_input.hepmc.gz"
xrdcp -f "root://eoscms.cern.ch/${Z_PATH}" "$Z_LOCAL"
echo "Z copiado: $(ls -lh "$Z_LOCAL")"

DIJET_LOCAL_ARGS=""
IFS=';' read -ra DIJET_ARR <<< "$DIJET_PATHS_STR"
i=0
for DPATH in "${DIJET_ARR[@]}"; do
    [ -z "$DPATH" ] && continue
    DLOCAL="dijet_input_${i}.hepmc.gz"
    xrdcp -f "root://eoscms.cern.ch/${DPATH}" "$DLOCAL"
    xrdcp -f "root://eoscms.cern.ch/${DPATH}.xsec.json" "${DLOCAL}.xsec.json"
    DIJET_LOCAL_ARGS="$DIJET_LOCAL_ARGS $DLOCAL"
    i=$((i+1))
done
echo "Dijet copiados: $i arquivo(s) (+ sidecars)"

echo "--- Rodando mix_events_worker ---"
OUTPUT_LOCAL="mixed_seed${SEED}.hepmc.gz"
EXTRA_OPTS=""
[ -n "$MIX_PTZMAX" ]    && EXTRA_OPTS="$EXTRA_OPTS --z-ptz-max $MIX_PTZMAX"
[ -n "$MIX_SIGMA_EFF" ] && EXTRA_OPTS="$EXTRA_OPTS --sigma-eff-mb $MIX_SIGMA_EFF"
if [ "$MIX_PRE_NJ" -gt 0 ]; then
    EXTRA_OPTS="$EXTRA_OPTS --dijet-min-jet-pt $MIX_PRE_PT --dijet-min-njets $MIX_PRE_NJ"
fi
EXTRA_OPTS="$EXTRA_OPTS --z-jet-veto-mode $MIX_Z_VETO_MODE --z-jet-veto-pt $MIX_Z_VETO_PT --z-jet-veto-r $MIX_Z_VETO_R --z-jet-veto-eta $MIX_Z_VETO_ETA --muon-jet-dr $MIX_MU_JET_DR"

python3 -m analysis.event_mixing.src.mix_events_worker \
    --z-file "$Z_LOCAL" \
    --dijet-files $DIJET_LOCAL_ARGS \
    --output "$OUTPUT_LOCAL" \
    --seed "$SEED" \
    --partners-per-z "$MIX_K" \
    --n-partners "$MIX_N" \
    $EXTRA_OPTS

[ -f "$OUTPUT_LOCAL" ] || { echo "ERRO: $OUTPUT_LOCAL nao gerado!"; exit 1; }
[ -f "${OUTPUT_LOCAL}.mix.json" ] || { echo "ERRO: ${OUTPUT_LOCAL}.mix.json nao gerado!"; exit 1; }

echo "--- Enviando para EOS ---"
OUTPUT_NAME="mixed_zdijet_seed${SEED}_${PROCESS_ID}.hepmc.gz"
EOS_DEST="root://eoscms.cern.ch/${EOS_OUT_BASE}/${OUTPUT_NAME}"
EOS_DEST_FS="${EOS_OUT_BASE}/${OUTPUT_NAME}"

xrdcp -f "$OUTPUT_LOCAL" "$EOS_DEST"
xrdcp -f "${OUTPUT_LOCAL}.mix.json" "${EOS_DEST}.mix.json"

EOS_SIZE=$(xrdfs eoscms.cern.ch stat "$EOS_DEST_FS" 2>/dev/null | grep "Size:" | awk '{print $2}' || echo "0")
LOCAL_SIZE=$(wc -c < "$OUTPUT_LOCAL")
echo "Local : $LOCAL_SIZE bytes | EOS : $EOS_SIZE bytes"
if [ "$EOS_SIZE" != "$LOCAL_SIZE" ]; then
    echo "AVISO: tamanho local ($LOCAL_SIZE) != EOS ($EOS_SIZE)"
fi

rm -f "$Z_LOCAL" $DIJET_LOCAL_ARGS dijet_input_*.xsec.json "$OUTPUT_LOCAL" "${OUTPUT_LOCAL}.mix.json"
echo "========== JOB DONE (mixing) =========="
date
