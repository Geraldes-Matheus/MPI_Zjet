#!/bin/bash
# =============================================================================
# run_gen_zj_secondhard.sh
#
# Gera eventos Z/gamma* -> mu+mu- + second hard QCD 2->2 usando Pythia8.
#
# Argumentos:
#   $1 = MPI_LABEL        : "on" ou "off" (identificador da amostra)
#   $2 = SEED             : argumento mantido para compatibilidade com o .sub
#   $3 = PROCESS_ID       : identificador do job
#
# Configuracoes:
#   NEVENTS               : numero de eventos solicitados
#   PTHAT_MIN_SECOND      : pTHat minimo do segundo processo (GeV)
# =============================================================================

set -euo pipefail

if [[ $# -ne 4 ]]; then
    echo "ERRO: esperados 4 argumentos, recebidos $#"
    printf 'Argumentos recebidos:'
    printf ' <%s>' "$@"
    echo
    echo "Uso: $0 <MPI_LABEL> <PROCESS_ID> <NEVENTS> <PTHAT_MIN_SECOND>"
    exit 1
fi

MPI_LABEL="${1:?ERRO: MPI_LABEL ausente}"
PROCESS_ID="${2:?ERRO: PROCESS_ID ausente}"
NEVENTS="${3:?ERRO: NEVENTS ausente}"
PTHAT_MIN_SECOND="${4:?ERRO: PTHAT_MIN_SECOND ausente}"

if [[ "$MPI_LABEL" != "on" && "$MPI_LABEL" != "off" ]]; then
    echo "ERRO: MPI_LABEL deve ser on ou off"
    exit 1
fi

# Validar identificador do job
if ! [[ "$PROCESS_ID" =~ ^[0-9]+$ ]]; then
    echo "ERRO: PROCESS_ID invalido: $PROCESS_ID"
    exit 1
fi

# A interface do gerador exige uma seed entre 1 e 900000000.
# Mantemos seeds distintas entre as amostras on/off.
if [[ "$MPI_LABEL" == "on" ]]; then
    SEED=$((PROCESS_ID + 1))
else
    SEED=$((PROCESS_ID + 501))
fi

if (( SEED < 1 || SEED > 900000000 )); then
    echo "ERRO: seed fora do intervalo permitido: $SEED"
    exit 1
fi


if ! [[ "$NEVENTS" =~ ^[1-9][0-9]*$ ]]; then
    echo "ERRO: NEVENTS deve ser um inteiro positivo"
    exit 1
fi

if ! [[ "$PTHAT_MIN_SECOND" =~ ^[0-9]+([.][0-9]+)?$ ]]; then
    echo "ERRO: PTHAT_MIN_SECOND invalido: $PTHAT_MIN_SECOND"
    exit 1
fi

CMSSW_SRC="/afs/cern.ch/user/m/mgeralde/CMSSW_13_3_3/src"

GEN_SRC="/afs/cern.ch/user/m/mgeralde/MPI_Z+jets/mc_generation/pythia8/src/gen_zj_secondhard.cc"

EOS_HEPMC_BASE="/eos/cms/store/group/phys_smp/ec/mgeralde/MPI/Data/MC_MPI/Pythia8/truth/secondhard"

echo "========== GERADOR PYTHIA8 Z+jets SECOND HARD =========="
echo "MPI label        : $MPI_LABEL"
echo "Seed             : $SEED"
echo "Process ID       : $PROCESS_ID"
echo "Eventos pedidos  : $NEVENTS"
echo "pTHatMinSecond   : $PTHAT_MIN_SECOND GeV"
echo "Host             : $(hostname)"
echo "Date             : $(date)"
echo "Scratch          : $(pwd)"

# =============================================================================
# PASSO 1: Setup CMSSW
# =============================================================================
echo ""
echo "=== Setup CMSSW ==="

source /cvmfs/cms.cern.ch/cmsset_default.sh

export SCRAM_ARCH=el9_amd64_gcc12

cd "$CMSSW_SRC"
eval "$(scramv1 runtime -sh)"
cd -

echo "CMSSW OK: ${CMSSW_VERSION:-unknown}"

# =============================================================================
# PASSO 2: Paths do Pythia8 e HepMC no CVMFS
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

for dir in \
    "$PYTHIA8_INC" \
    "$PYTHIA8_LIB" \
    "$HEPMC_INC" \
    "$HEPMC_LIB"
do
    if [[ ! -d "$dir" ]]; then
        echo "ERRO: diretorio faltando: $dir"
        exit 1
    fi
done

if [[ ! -f "$GEN_SRC" ]]; then
    echo "ERRO: fonte C++ nao encontrada: $GEN_SRC"
    exit 1
fi

echo "Pythia8 : $PYTHIA8_BASE"
echo "HepMC   : $HEPMC_BASE"

# =============================================================================
# PASSO 3: Compilar
# =============================================================================
echo ""
echo "=== Compilando gen_zj_secondhard.cc ==="

g++ -O2 -std=c++17 "$GEN_SRC" -o gen_zj_secondhard \
    -I"${PYTHIA8_INC}" \
    -I"${HEPMC_INC}" \
    -L"${PYTHIA8_LIB}" -lpythia8 \
    -L"${HEPMC_LIB}" -lHepMC -lHepMCfio \
    -lz \
    -ldl \
    -Wl,-rpath,"${PYTHIA8_LIB}:${HEPMC_LIB}"

echo "Compilado:"
ls -lh gen_zj_secondhard

# =============================================================================
# PASSO 4: Rodar o gerador
# =============================================================================
echo ""
echo "=== Rodando gerador Pythia8 ==="
echo "Inicio: $(date)"

HEPMC_LOCAL="output_${MPI_LABEL}_seed${SEED}_${PROCESS_ID}.hepmc.gz"

./gen_zj_secondhard \
    "$HEPMC_LOCAL" \
    "$SEED" \
    "$NEVENTS" \
    "$PTHAT_MIN_SECOND"

echo "Fim: $(date)"

JSON_LOCAL="${HEPMC_LOCAL}.xsec.json"

if [[ ! -f "$HEPMC_LOCAL" ]]; then
    echo "ERRO: HepMC.gz nao gerado!"
    exit 1
fi

if [[ ! -f "$JSON_LOCAL" ]]; then
    echo "ERRO: arquivo de secao de choque nao gerado: $JSON_LOCAL"
    exit 1
fi

# Contar eventos HepMC
N_HEPMC=$(zcat "$HEPMC_LOCAL" | grep -c '^E ' || true)

echo "Eventos escritos : $N_HEPMC"
echo "Tamanho HepMC.gz : $(ls -lh "$HEPMC_LOCAL" | awk '{print $5}')"
echo "Arquivo xsec     : $JSON_LOCAL"

gzip -t "$HEPMC_LOCAL"
echo "Integridade gzip : OK"

# =============================================================================
# PASSO 5: Enviar HepMC.gz e JSON para EOS
# =============================================================================
echo ""
echo "=== Enviando arquivos para EOS ==="

HEPMC_NAME="gen_zj_mumu_secondhard_pythia8_mpi${MPI_LABEL}_seed${SEED}_${PROCESS_ID}.hepmc.gz"
JSON_NAME="${HEPMC_NAME}.xsec.json"

EOS_DIR="${EOS_HEPMC_BASE}/${MPI_LABEL}"
EOS_HEPMC_DEST="root://eoscms.cern.ch//${EOS_DIR}/${HEPMC_NAME}"
EOS_JSON_DEST="root://eoscms.cern.ch//${EOS_DIR}/${JSON_NAME}"

EOS_HEPMC_FS="${EOS_DIR}/${HEPMC_NAME}"
EOS_JSON_FS="${EOS_DIR}/${JSON_NAME}"

mv "$HEPMC_LOCAL" "$HEPMC_NAME"
mv "$JSON_LOCAL" "$JSON_NAME"

xrdcp -f "$HEPMC_NAME" "$EOS_HEPMC_DEST"
xrdcp -f "$JSON_NAME" "$EOS_JSON_DEST"

# =============================================================================
# PASSO 6: Verificar arquivos no EOS
# =============================================================================
echo ""
echo "=== Verificando arquivos no EOS ==="

for FILE in "$EOS_HEPMC_FS" "$EOS_JSON_FS"; do
    SIZE=$(xrdfs eoscms.cern.ch stat "$FILE" 2>/dev/null \
        | awk '/Size:/ {print $2; exit}' || true)

    if [[ -z "$SIZE" || "$SIZE" == "0" ]]; then
        echo "ERRO: arquivo ausente ou vazio no EOS: $FILE"
        exit 1
    fi

    echo "EOS OK: $FILE ($SIZE bytes)"
done

# =============================================================================
# LIMPEZA
# =============================================================================
rm -f "$HEPMC_NAME" "$JSON_NAME" gen_zj_secondhard

echo ""
echo "========== DONE =========="
echo "MPI              : $MPI_LABEL"
echo "Seed             : $SEED"
echo "Process ID       : $PROCESS_ID"
echo "Eventos escritos : $N_HEPMC"
echo "EOS HepMC        : $EOS_HEPMC_DEST"
echo "EOS JSON         : $EOS_JSON_DEST"
echo "Date             : $(date)"