#!/bin/bash
# =============================================================================
# run_gen_j_hardqcd.sh
#
# Wrapper HTCondor para gen_j_hardqcd.cc
#
# Argumentos:
#   $1 = MPI_LABEL
#   $2 = NEVENTS
#   $3 = PROCESS_ID
#   $4 = CLUSTER_ID
#   $5 = PTHAT_MIN
#   $6 = PTHAT_MAX
#
# Para o event mixing:
#   MPI_LABEL = off
#
# O gerador usa:
#   HardQCD:all = on
#   pTHatMin / pTHatMax definidos pelo bin
# =============================================================================

set -euo pipefail

MPI_LABEL=$1
NEVENTS=$2
PROCESS_ID=$3
CLUSTER_ID=$4
PTHAT_MIN=$5
PTHAT_MAX=$6

if [ -z "$MPI_LABEL" ] || \
   [ -z "$NEVENTS" ] || \
   [ -z "$PROCESS_ID" ] || \
   [ -z "$CLUSTER_ID" ] || \
   [ -z "$PTHAT_MIN" ] || \
   [ -z "$PTHAT_MAX" ]; then

    echo "ERRO: argumentos faltando"
    echo "Uso:"
    echo "$0 <on|off> <nevents> <process_id> <cluster_id> <pTHatMin> <pTHatMax>"
    exit 1
fi

if [ "$MPI_LABEL" != "off" ]; then
    echo "ERRO: para event mixing esta campanha deve usar MPI=off."
    echo "       MPI on deve ser gerado separadamente para a analise da Eq. (5)."
fi

# -------------------------------------------------------------------------
# Seed
# -------------------------------------------------------------------------

SEED=$(( (CLUSTER_ID * 100003 + PROCESS_ID * 7919) % 899999999 + 1 ))

echo "Seed calculada : $SEED"
echo "Cluster        : $CLUSTER_ID"
echo "Process        : $PROCESS_ID"

# -------------------------------------------------------------------------
# Paths
# -------------------------------------------------------------------------

CMSSW_SRC="/afs/cern.ch/user/m/mgeralde/CMSSW_13_3_3/src"

GEN_SRC="/afs/cern.ch/user/m/mgeralde/MPI_Z+jets/mc_generation/pythia8/src/gen_j_hardqcd.cc"

EOS_HEPMC_BASE="/eos/cms/store/group/phys_smp/ec/mgeralde/MPI/Data/MC_MPI/Pythia8/mixing/DijetOnly"

# -------------------------------------------------------------------------
# Informacoes
# -------------------------------------------------------------------------

echo ""
echo "============================================================"
echo "      PYTHIA8 HardQCD -- EVENT MIXING"
echo "============================================================"
echo "MPI          : $MPI_LABEL"
echo "NEVENTS      : $NEVENTS"
echo "pTHatMin     : $PTHAT_MIN GeV"
echo "pTHatMax     : $PTHAT_MAX GeV"
echo "Seed         : $SEED"
echo "Process ID   : $PROCESS_ID"
echo "Cluster ID   : $CLUSTER_ID"
echo "Host         : $(hostname)"
echo "Date         : $(date)"
echo "============================================================"

# -------------------------------------------------------------------------
# Setup CMSSW
# -------------------------------------------------------------------------

source /cvmfs/cms.cern.ch/cmsset_default.sh

export SCRAM_ARCH=el9_amd64_gcc12

cd "$CMSSW_SRC"
eval "$(scramv1 runtime -sh)"
cd -

echo "CMSSW OK: $CMSSW_VERSION"

# -------------------------------------------------------------------------
# Pythia8 / HepMC
# -------------------------------------------------------------------------

PYTHIA8_BASE="/cvmfs/cms.cern.ch/el9_amd64_gcc12/external/pythia8/309-f27d87500f74d0150218328b5271e876"

HEPMC_BASE="/cvmfs/cms.cern.ch/el9_amd64_gcc12/external/hepmc/2.06.10-db64552c0ab28562be049cf5c3d31c99"

PYTHIA8_INC="${PYTHIA8_BASE}/include"
PYTHIA8_LIB="${PYTHIA8_BASE}/lib"

export PYTHIA8DATA="${PYTHIA8_BASE}/share/Pythia8/xmldoc"

HEPMC_INC="${HEPMC_BASE}/include"
HEPMC_LIB="${HEPMC_BASE}/lib"

for dir in "$PYTHIA8_INC" "$PYTHIA8_LIB" "$HEPMC_INC" "$HEPMC_LIB"; do
    if [ ! -d "$dir" ]; then
        echo "ERRO: diretorio inexistente:"
        echo "$dir"
        exit 1
    fi
done

# -------------------------------------------------------------------------
# Compilar
# -------------------------------------------------------------------------

echo ""
echo "=== Compilando gen_j_hardqcd.cc ==="

cp "$GEN_SRC" gen_j_hardqcd.cc

g++ -O2 gen_j_hardqcd.cc \
    -o gen_j_hardqcd \
    -I"${PYTHIA8_INC}" \
    -I"${HEPMC_INC}" \
    -L"${PYTHIA8_LIB}" -lpythia8 \
    -L"${HEPMC_LIB}" -lHepMC -lHepMCfio \
    -lz \
    -ldl \
    -Wl,-rpath,"${PYTHIA8_LIB}:${HEPMC_LIB}"

echo "Executavel:"
ls -lh gen_j_hardqcd

# -------------------------------------------------------------------------
# Rodar
# -------------------------------------------------------------------------

echo ""
echo "=== Rodando Pythia8 ==="
echo "Inicio: $(date)"

HEPMC_LOCAL="output_hardqcd_${PTHAT_MIN}_${PTHAT_MAX}_${MPI_LABEL}_seed${SEED}.hepmc.gz"

./gen_j_hardqcd \
    "$MPI_LABEL" \
    "$HEPMC_LOCAL" \
    "$SEED" \
    "$NEVENTS" \
    "$PTHAT_MIN" \
    "$PTHAT_MAX"

echo "Fim: $(date)"

# -------------------------------------------------------------------------
# Validacao
# -------------------------------------------------------------------------

if [ ! -f "$HEPMC_LOCAL" ]; then
    echo "ERRO: HepMC.gz nao foi gerado!"
    exit 1
fi

N_HEPMC=$(zcat "$HEPMC_LOCAL" | grep -c "^E " || true)

echo "Eventos no HepMC.gz : $N_HEPMC"
echo "Tamanho HepMC.gz    : $(ls -lh "$HEPMC_LOCAL" | awk '{print $5}')"

gzip -t "$HEPMC_LOCAL"

echo "Integridade gzip: OK"

# -------------------------------------------------------------------------
# Enviar para EOS
# -------------------------------------------------------------------------

echo ""
echo "=== Enviando para EOS ==="

HEPMC_NAME="gen_j_hardqcd_mixing_A14_mpi${MPI_LABEL}_pthat${PTHAT_MIN}_${PTHAT_MAX}_seed${SEED}_${PROCESS_ID}.hepmc.gz"

EOS_DEST="root://eoscms.cern.ch//${EOS_HEPMC_BASE}/${HEPMC_NAME}"
EOS_DEST_FS="${EOS_HEPMC_BASE}/${HEPMC_NAME}"

mv "$HEPMC_LOCAL" "$HEPMC_NAME"

xrdcp -f "$HEPMC_NAME" "$EOS_DEST"

EOS_SIZE=$(
    xrdfs eoscms.cern.ch stat "$EOS_DEST_FS" 2>/dev/null |
    grep "Size:" |
    awk '{print $2}' || echo "0"
)

LOCAL_SIZE=$(wc -c < "$HEPMC_NAME")

echo "Local : $LOCAL_SIZE bytes"
echo "EOS   : $EOS_SIZE bytes"

if [ "$EOS_SIZE" != "$LOCAL_SIZE" ]; then
    echo "AVISO: tamanho local != tamanho EOS"
fi

# -------------------------------------------------------------------------
# Sidecar JSON
#
# O gen_j_hardqcd.cc já gera o .xsec.json.
# Precisamos copiar também esse sidecar.
# -------------------------------------------------------------------------

JSON_LOCAL="${HEPMC_NAME}.xsec.json"

# O gerador criou originalmente:
# output_....hepmc.gz.xsec.json
#
# Como renomeamos o HepMC, renomeamos também o JSON correspondente.

ORIGINAL_JSON="${HEPMC_LOCAL}.xsec.json"

if [ -f "$ORIGINAL_JSON" ]; then
    mv "$ORIGINAL_JSON" "$JSON_LOCAL"
fi

if [ -f "$JSON_LOCAL" ]; then
    JSON_DEST="root://eoscms.cern.ch//${EOS_HEPMC_BASE}/${JSON_LOCAL}"
    xrdcp -f "$JSON_LOCAL" "$JSON_DEST"
    echo "Sidecar enviado: $JSON_LOCAL"
else
    echo "ERRO: sidecar .xsec.json nao encontrado!"
    exit 1
fi

# -------------------------------------------------------------------------
# Limpeza
# -------------------------------------------------------------------------

rm -f "$HEPMC_NAME" "$JSON_LOCAL" gen_j_hardqcd gen_j_hardqcd.cc

echo ""
echo "============================================================"
echo "DONE"
echo "MPI          : $MPI_LABEL"
echo "pTHat        : $PTHAT_MIN - $PTHAT_MAX GeV"
echo "Seed         : $SEED"
echo "Eventos      : $N_HEPMC"
echo "EOS          : $EOS_DEST"
echo "============================================================"
