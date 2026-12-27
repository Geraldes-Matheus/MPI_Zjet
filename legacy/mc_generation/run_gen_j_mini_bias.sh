#!/bin/bash
# =============================================================================
# run_gen_j_mini_bias.sh
# Wrapper HTCondor para o gerador Pythia8 MinBias
# (ingrediente do event mixing).
#
# Argumentos (passados pelo submit file):
#   $1 = MPI_LABEL  : "on" ou "off" (recomendado: off, ver nota no submit)
#   $2 = NEVENTS    : eventos gerados neste job
#   $3 = PROCESS_ID : $(Process) do Condor
#   $4 = CLUSTER_ID : $(Cluster) do Condor
# =============================================================================

set -e

MPI_LABEL=$1
NEVENTS=$2
PROCESS_ID=$3
CLUSTER_ID=$4

if [ -z "$MPI_LABEL" ] || [ -z "$NEVENTS" ] || [ -z "$PROCESS_ID" ] || [ -z "$CLUSTER_ID" ]; then
    echo "ERRO: argumentos faltando"
    echo "Uso: $0 <on|off> <nevents> <process_id> <cluster_id>"
    exit 1
fi

if [ "$MPI_LABEL" == "on" ]; then
    echo "AVISO: MPI_LABEL=on para a amostra dijet-only do event mixing."
    echo "       O procedimento recomendado para o mixing e MPI off nos dois"
    echo "       ingredientes (ver discussao sobre double-counting de UE)."
    echo "       Prosseguindo mesmo assim, assumindo uso intencional (cross-check)."
fi

SEED=$(( (CLUSTER_ID * 100003 + PROCESS_ID * 7919) % 899999999 + 1 ))
echo "Seed calculada : $SEED  (Cluster=$CLUSTER_ID, Process=$PROCESS_ID)"

CMSSW_SRC="/afs/cern.ch/user/m/mgeralde/CMSSW_13_3_3/src"
GEN_SRC="/afs/cern.ch/user/m/mgeralde/MPI_Z+jets/mc_generation/pythia8/src/gen_dijet.cc"
EOS_HEPMC_BASE="/eos/cms/store/group/phys_smp/ec/mgeralde/MPI/Data/MC_MPI/Pythia8/mixing/DijetOnly"

echo "========== GERADOR PYTHIA8 dijet-only / MinBias (mixing, gz) =========="
echo "MPI label  : $MPI_LABEL"
echo "NEVENTS    : $NEVENTS"
echo "Seed       : $SEED"
echo "Process ID : $PROCESS_ID"
echo "Cluster ID : $CLUSTER_ID"
echo "Host       : $(hostname)"
echo "Date       : $(date)"
echo "Scratch    : $(pwd)"

# =============================================================================
# PASSO 1: Setup CMSSW
# =============================================================================
echo ""
echo "=== Setup CMSSW ==="
source /cvmfs/cms.cern.ch/cmsset_default.sh
export SCRAM_ARCH=el9_amd64_gcc12
cd $CMSSW_SRC
eval $(scramv1 runtime -sh)
cd -
echo "CMSSW OK: $CMSSW_VERSION"

# =============================================================================
# PASSO 2: Paths fixos (CVMFS)
# =============================================================================
echo ""
echo "=== Usando Pythia8/HepMC do CVMFS ==="

PYTHIA8_BASE="/cvmfs/cms.cern.ch/el9_amd64_gcc12/external/pythia8/309-f27d87500f74d0150218328b5271e876"
HEPMC_BASE="/cvmfs/cms.cern.ch/el9_amd64_gcc12/external/hepmc/2.06.10-db64552c0ab28562be049cf5c3d31c99"

PYTHIA8_INC="${PYTHIA8_BASE}/include"
PYTHIA8_LIB="${PYTHIA8_BASE}/lib"
export PYTHIA8DATA="${PYTHIA8_BASE}/share/Pythia8/xmldoc"

HEPMC_INC="${HEPMC_BASE}/include"
HEPMC_LIB="${HEPMC_BASE}/lib"

for dir in "$PYTHIA8_INC" "$PYTHIA8_LIB" "$HEPMC_INC" "$HEPMC_LIB"; do
    if [ ! -d "$dir" ]; then
        echo "ERRO: diretorio faltando: $dir"
        exit 1
    fi
done

# =============================================================================
# PASSO 3: Compilar
# =============================================================================
echo ""
echo "=== Compilando gen_dijet.cc ==="

cp "$GEN_SRC" gen_dijet.cc

g++ -O2 gen_dijet.cc -o gen_dijet \
    -I"${PYTHIA8_INC}" \
    -I"${HEPMC_INC}" \
    -L"${PYTHIA8_LIB}" -lpythia8 \
    -L"${HEPMC_LIB}" -lHepMC -lHepMCfio \
    -lz \
    -ldl \
    -Wl,-rpath,"${PYTHIA8_LIB}:${HEPMC_LIB}"

echo "Compilado: $(ls -lh gen_dijet)"

# =============================================================================
# PASSO 4: Rodar o gerador
# =============================================================================
echo ""
echo "=== Rodando gerador Pythia8 (dijet-only) ==="
echo "Inicio: $(date)"

HEPMC_LOCAL="output_dijet_${MPI_LABEL}_seed${SEED}.hepmc.gz"
./gen_dijet "$MPI_LABEL" "$HEPMC_LOCAL" "$SEED" "$NEVENTS"

echo "Fim: $(date)"

[ -f "$HEPMC_LOCAL" ] || { echo "ERRO: HepMC.gz nao gerado!"; exit 1; }

N_HEPMC=$(zcat "$HEPMC_LOCAL" | grep -c "^E " || echo 0)
echo "Eventos no HepMC.gz : $N_HEPMC"
echo "Tamanho HepMC.gz    : $(ls -lh $HEPMC_LOCAL | awk '{print $5}')"

gzip -t "$HEPMC_LOCAL" && echo "Integridade gz: OK" \
                       || { echo "ERRO: arquivo gz corrompido!"; exit 1; }

# =============================================================================
# PASSO 5: Enviar HepMC.gz para EOS
# =============================================================================
echo ""
echo "=== Enviando HepMC.gz para EOS ==="

HEPMC_NAME="gen_dijetonly_mixing_A14_mpi${MPI_LABEL}_seed${SEED}_${PROCESS_ID}.hepmc.gz"
EOS_DEST="root://eoscms.cern.ch//${EOS_HEPMC_BASE}/${MPI_LABEL}/${HEPMC_NAME}"
EOS_DEST_FS="${EOS_HEPMC_BASE}/${MPI_LABEL}/${HEPMC_NAME}"

mv "$HEPMC_LOCAL" "$HEPMC_NAME"
xrdcp -f "$HEPMC_NAME" "$EOS_DEST"

EOS_SIZE=$(xrdfs eoscms.cern.ch stat "$EOS_DEST_FS" 2>/dev/null \
    | grep "Size:" | awk '{print $2}' || echo "0")
LOCAL_SIZE=$(wc -c < "$HEPMC_NAME")
echo "Local : $LOCAL_SIZE bytes"
echo "EOS   : $EOS_SIZE bytes"

if [ "$EOS_SIZE" != "$LOCAL_SIZE" ]; then
    echo "AVISO: tamanho local ($LOCAL_SIZE) != EOS ($EOS_SIZE)"
fi

# =============================================================================
# LIMPEZA
# =============================================================================
rm -f "$HEPMC_NAME" gen_dijet gen_dijet.cc 2>/dev/null || true

echo ""
echo "========== DONE (dijet-only) =========="
echo "MPI        : $MPI_LABEL"
echo "Seed       : $SEED"
echo "Eventos    : $N_HEPMC"
echo "EOS        : $EOS_DEST"
echo "Date       : $(date)"
