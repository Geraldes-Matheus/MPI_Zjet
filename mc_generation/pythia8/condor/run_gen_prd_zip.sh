#!/bin/bash
# =============================================================================
# run_gen_prd_zip.sh
# Wrapper HTCondor para o gerador Pythia8 (Z/gamma* -> mu+ mu-) com saída .hepmc.gz
#
# Argumentos:
#   $1 = MPI_LABEL  : "on" ou "off"
#   $2 = SEED       : semente para o gerador
#   $3 = PROCESS_ID : (opcional) identificador para nomear o arquivo
# =============================================================================

set -e

MPI_LABEL=$1
PROCESS_ID=$2

if [ -z "$MPI_LABEL" ] || [ -z "$PROCESS_ID" ]; then
    echo "ERRO: argumentos faltando"
    echo "Uso: $0 <on|off> <process_id>"
    exit 1
fi

# Calcular seed único
if [ "$MPI_LABEL" == "on" ]; then
    SEED=$((PROCESS_ID + 1))       # 1..500
else
    SEED=$((PROCESS_ID + 501))     # 501..1000
fi

CMSSW_SRC="/afs/cern.ch/user/m/mgeralde/CMSSW_13_3_3/src"
GEN_SRC="/afs/cern.ch/user/m/mgeralde/MPI_Z+jets/mc_generation/pythia8/src/gen_Zj_prd_sps_zip.cc"
#EOS_HEPMC_BASE="/eos/cms/store/group/phys_smp/ec/mgeralde/MPI/Data/MC_MPI/Pythia8/prd"
EOS_HEPMC_BASE="/eos/cms/store/group/phys_smp/ec/mgeralde/MPI/Data/MC_MPI/Pythia8/truth"

echo "========== GERADOR PYTHIA8 Z/gamma* -> mu+ mu- (gz) =========="
echo "MPI label  : $MPI_LABEL"
echo "Seed       : $SEED"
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
# =============================================================================
echo ""
echo "=== Compilando gen_Zj_prd_zip.cc ==="

cp "$GEN_SRC" gen_Zj_prd_zip.cc

g++ -O2 gen_Zj_prd_zip.cc -o gen_Zj_prd_zip \
    -I"${PYTHIA8_INC}" \
    -I"${HEPMC_INC}" \
    -L"${PYTHIA8_LIB}" -lpythia8 \
    -L"${HEPMC_LIB}" -lHepMC -lHepMCfio \
    -lz \
    -ldl \
    -Wl,-rpath,"${PYTHIA8_LIB}:${HEPMC_LIB}"

echo "Compilado: $(ls -lh gen_Zj_prd_zip)"

# =============================================================================
# PASSO 4: Rodar o gerador
# =============================================================================
echo ""
echo "=== Rodando gerador Pythia8 ==="
echo "Inicio: $(date)"

HEPMC_LOCAL="output_${MPI_LABEL}_seed${SEED}.hepmc.gz"
./gen_Zj_prd_zip "$MPI_LABEL" "$HEPMC_LOCAL" "$SEED"

echo "Fim: $(date)"

[ -f "$HEPMC_LOCAL" ] || { echo "ERRO: HepMC.gz nao gerado!"; exit 1; }

# Contar eventos no gz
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

HEPMC_NAME="gen_zj_mumu_prd_pythia_A14_mpi${MPI_LABEL}_seed${SEED}_${PROCESS_ID}.hepmc.gz"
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
    echo "AVISO: tamanho local ($LOCAL_SIZE) != EOS ($EOS_SIZE)"
fi

# =============================================================================
# LIMPEZA
# =============================================================================
rm -f "$HEPMC_NAME" gen_Zj_prd_zip gen_Zj_prd_zip.cc 2>/dev/null || true

echo ""
echo "========== DONE =========="
echo "MPI        : $MPI_LABEL"
echo "Seed       : $SEED"
echo "Eventos    : $N_HEPMC"
echo "EOS        : $EOS_DEST"
echo "Date       : $(date)"
