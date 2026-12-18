#!/bin/bash
# =============================================================================
# run_shower_prd.sh
# Wrapper HTCondor para o shower POWHEG+Pythia8.
#
# Para cada arquivo LHE no EOS:
#   1. Copia o LHE do EOS para o scratch local
#   2. Compila shower_zjets_prd.cc (dentro do CMSSW)
#   3. Roda o shower (MPI on ou off)
#   4. Envia o HepMC.gz resultante para o EOS
#
# Argumentos (passados pelo submit file):
#   $1 = MPI_LABEL  : "on" ou "off"
#   $2 = LHE_PATH   : caminho absoluto do .lhe no EOS (sem prefixo xroot)
#   $3 = PROCESS_ID : $(Process) do Condor
# =============================================================================

set -e

MPI_LABEL=$1
LHE_EOS_PATH=$2
PROCESS_ID=$3
CLUSTER_ID=$4

if [ -z "$MPI_LABEL" ] || [ -z "$LHE_EOS_PATH" ] || [ -z "$PROCESS_ID" ] || [ -z "$CLUSTER_ID" ]; then
    echo "ERRO: argumentos faltando"
    echo "Uso: $0 <on|off> <lhe_eos_path> <process_id> <cluster_id>"
    exit 1
fi

# Seed unica e deterministica por job, sem risco de estourar o range do
# Pythia8 (1..900000000) mesmo com Cluster/Process grandes, e sem colidir
# entre diferentes submissoes (Cluster muda a cada condor_submit).
SEED=$(( (CLUSTER_ID * 100003 + PROCESS_ID * 7919) % 899999999 + 1 ))
echo "Seed calculada : $SEED  (Cluster=$CLUSTER_ID, Process=$PROCESS_ID)"

CMSSW_SRC="/afs/cern.ch/user/m/mgeralde/CMSSW_13_3_3/src"
SHOWER_SRC="/afs/cern.ch/user/m/mgeralde/MPI_Z+jets/mc_generation/pythia8/src/shower_zjets_prd_sts1_zip.cc"
EOS_HEPMC_BASE="/eos/cms/store/group/phys_smp/ec/mgeralde/MPI/Data/MC_MPI/Pythia8/prd/"

echo "========== SHOWER POWHEG+Pythia8 (gz) =========="
echo "MPI label  : $MPI_LABEL"
echo "LHE path   : $LHE_EOS_PATH"
echo "Process ID : $PROCESS_ID"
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

echo "Pythia8 : $PYTHIA8_BASE"
echo "HepMC   : $HEPMC_BASE"

for dir in "$PYTHIA8_INC" "$PYTHIA8_LIB" "$HEPMC_INC" "$HEPMC_LIB"; do
    if [ ! -d "$dir" ]; then
        echo "ERRO: diretorio faltando: $dir"
        exit 1
    fi
done

# =============================================================================
# PASSO 3: Compilar
# Adiciona -lz para o GzipWriter (zlib ja disponivel no sistema)
# =============================================================================
echo ""
echo "=== Compilando shower_zjets_prd.cc ==="

cp "$SHOWER_SRC" shower_zjets_prd.cc

g++ -O2 shower_zjets_prd.cc -o shower_zjets_prd \
    -I"${PYTHIA8_INC}" \
    -I"${HEPMC_INC}" \
    -L"${PYTHIA8_LIB}" -lpythia8 \
    -L"${HEPMC_LIB}" -lHepMC -lHepMCfio \
    -lz \
    -ldl \
    -Wl,-rpath,"${PYTHIA8_LIB}:${HEPMC_LIB}"

echo "Compilado: $(ls -lh shower_zjets_prd)"

# =============================================================================
# PASSO 4: Copiar o LHE do EOS para o scratch local
# =============================================================================
echo ""
echo "=== Copiando LHE do EOS ==="

LHE_LOCAL="input.lhe"
xrdcp -f "root://eoscms.cern.ch/${LHE_EOS_PATH}" "$LHE_LOCAL"
echo "Copiado: $(ls -lh $LHE_LOCAL)"

N_LHE=$(grep -c "</event>" "$LHE_LOCAL" || echo 0)
echo "Eventos no LHE: $N_LHE"
[ "$N_LHE" -eq 0 ] && { echo "ERRO: LHE sem eventos!"; exit 1; }

# =============================================================================
# PASSO 5: Rodar o shower Pythia8
# Saida agora e .hepmc.gz — passar extensao correta ao executavel
# =============================================================================
echo ""
echo "=== Rodando shower Pythia8 ==="
echo "Inicio: $(date)"

HEPMC_LOCAL="output.hepmc.gz"
./shower_zjets_prd "$LHE_LOCAL" "$MPI_LABEL" "$HEPMC_LOCAL" "$SEED"

echo "Fim: $(date)"

[ -f "$HEPMC_LOCAL" ] || { echo "ERRO: HepMC.gz nao gerado!"; exit 1; }

# Contar eventos no gz: cada evento comeca com linha "E "
# zcat descomprime on-the-fly; grep -c e robusto para arquivos grandes
N_HEPMC=$(zcat "$HEPMC_LOCAL" | grep -c "^E " || echo 0)
echo "Eventos no HepMC.gz : $N_HEPMC"
echo "Tamanho HepMC.gz    : $(ls -lh $HEPMC_LOCAL | awk '{print $5}')"

# Verificacao minima de integridade: gz valido?
gzip -t "$HEPMC_LOCAL" && echo "Integridade gz: OK" \
                       || { echo "ERRO: arquivo gz corrompido!"; exit 1; }

# =============================================================================
# PASSO 6: Enviar HepMC.gz para EOS
# =============================================================================
echo ""
echo "=== Enviando HepMC.gz para EOS ==="

HEPMC_NAME="zip_zj_mumu_prd_powhegpythia_mpi${MPI_LABEL}_${PROCESS_ID}_seed${SEED}.hepmc.gz"
EOS_DEST="root://eoscms.cern.ch//${EOS_HEPMC_BASE}/${MPI_LABEL}/${HEPMC_NAME}"
EOS_DEST_FS="${EOS_HEPMC_BASE}/${MPI_LABEL}/${HEPMC_NAME}"

mv "$HEPMC_LOCAL" "$HEPMC_NAME"
xrdcp -f "$HEPMC_NAME" "$EOS_DEST"

# Verificar tamanho no EOS vs local
EOS_SIZE=$(xrdfs eoscms.cern.ch stat "$EOS_DEST_FS" 2>/dev/null \
    | grep "Size:" | awk '{print $2}' || echo "0")
LOCAL_SIZE=$(wc -c < "$HEPMC_NAME")
echo "Local : $LOCAL_SIZE bytes"
echo "EOS   : $EOS_SIZE bytes"

if [ "$EOS_SIZE" != "$LOCAL_SIZE" ]; then
    echo "AVISO: tamanho local ($LOCAL_SIZE) != EOS ($EOS_SIZE) — verificar transferencia"
fi

# =============================================================================
# LIMPEZA
# =============================================================================
rm -f "$LHE_LOCAL" "$HEPMC_NAME" shower_zjets_prd shower_zjets_prd.cc 2>/dev/null || true

echo ""
echo "========== DONE =========="
echo "MPI        : $MPI_LABEL"
echo "Eventos    : $N_HEPMC"
echo "EOS        : $EOS_DEST"
echo "Date       : $(date)"