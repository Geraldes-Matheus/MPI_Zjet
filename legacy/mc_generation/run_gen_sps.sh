#!/bin/bash
# =============================================================================
# run_gen_truth.sh
# Gera Z->mumu+jatos (MPI ON) com marcacao de DPS (gen_zj_truth.cc) e converte
# para npz v2 (truth_to_npz.py) para varios limiares fthr.
#
# Argumentos: $1=NEVENTS  $2=PROCESS_ID  $3=CLUSTER_ID
# =============================================================================
set -e

NEVENTS=$1
PROCESS_ID=$2
CLUSTER_ID=$3

if [ -z "$NEVENTS" ] || [ -z "$PROCESS_ID" ] || [ -z "$CLUSTER_ID" ]; then
    echo "Uso: $0 <nevents> <process_id> <cluster_id>"; exit 1
fi

SEED=$(( (CLUSTER_ID * 100003 + PROCESS_ID * 7919) % 899999999 + 1 ))
TAG="${CLUSTER_ID}_${PROCESS_ID}"
FTHRS="0.3 0.5 0.7 1.0"

# --- AJUSTE ESTES CAMINHOS ---
CMSSW_SRC="/afs/cern.ch/user/m/mgeralde/CMSSW_13_3_3/src"
GEN_SRC="/afs/cern.ch/user/m/mgeralde/MPI_Z+jets/mc_generation/pythia8/src/gen_zj_truth.cc"
ANA_SRC="/afs/cern.ch/user/m/mgeralde/MPI_Z+jets/analysis/mix/src"   # onoff_common.py e truth_to_npz.py
EOS_BASE="/eos/cms/store/group/phys_smp/ec/mgeralde/MPI/Data/MC_MPI/Pythia8/truth"

echo "Seed=$SEED Tag=$TAG NEVENTS=$NEVENTS Host=$(hostname) Date=$(date)"

# ---------------- CMSSW ----------------
source /cvmfs/cms.cern.ch/cmsset_default.sh
export SCRAM_ARCH=el9_amd64_gcc12
cd $CMSSW_SRC
eval $(scramv1 runtime -sh)
cd -

# ---------------- paths (CVMFS) ----------------
PYTHIA8_BASE="/cvmfs/cms.cern.ch/el9_amd64_gcc12/external/pythia8/309-f27d87500f74d0150218328b5271e876"
export PYTHIA8DATA="${PYTHIA8_BASE}/share/Pythia8/xmldoc"

# FastJet: pega do CMSSW (se falhar, tenta fastjet-config)
FASTJET_BASE=$(scram tool tag fastjet FASTJET_BASE 2>/dev/null || true)
if [ -z "$FASTJET_BASE" ] && command -v fastjet-config >/dev/null; then
    FASTJET_BASE=$(fastjet-config --prefix)
fi
for dir in "$PYTHIA8_BASE/include" "$PYTHIA8_BASE/lib" "$FASTJET_BASE/include" "$FASTJET_BASE/lib"; do
    [ -d "$dir" ] || { echo "ERRO: diretorio faltando: $dir"; exit 1; }
done
echo "FASTJET_BASE=$FASTJET_BASE"

# ---------------- compilar ----------------
cp "$GEN_SRC" gen_zj_truth.cc
g++ -O2 -std=c++17 gen_zj_truth.cc -o gen_zj_truth \
    -I"${PYTHIA8_BASE}/include" -I"${FASTJET_BASE}/include" \
    -L"${PYTHIA8_LIB:-$PYTHIA8_BASE/lib}" -lpythia8 \
    -L"${FASTJET_BASE}/lib" -lfastjet \
    -ldl -Wl,-rpath,"${PYTHIA8_BASE}/lib:${FASTJET_BASE}/lib"
echo "Compilado: $(ls -lh gen_zj_truth | awk '{print $5}')"

# ---------------- gerar ----------------
PREFIX="truth_${TAG}"
echo "Inicio gerador: $(date)"
./gen_zj_truth "$PREFIX" "$SEED" "$NEVENTS"
echo "Fim gerador: $(date)"

[ -s "${PREFIX}.truth.json" ] || { echo "ERRO: truth.json ausente"; exit 1; }
[ -f "${PREFIX}.cat.txt" ]    || { echo "ERRO: cat.txt ausente"; exit 1; }
python3 -c "import json;d=json.load(open('${PREFIX}.truth.json'));print('Z incl/cz10:',d['nz'][0],d['nz'][2],' N>=2j linhas:',sum(1 for l in open('${PREFIX}.cat.txt') if l[0]!='#'))"

# ---------------- converter para npz (um diretorio por fthr) ----------------
cp "$ANA_SRC/onoff_common.py" "$ANA_SRC/truth_to_npz.py" .
for F in $FTHRS; do
    FTAG=$(echo $F | tr '.' 'p')
    mkdir -p npz_f${FTAG}
    python3 truth_to_npz.py "$PREFIX" "npz_f${FTAG}" "$TAG" --fthr "$F"
done

# ---------------- enviar para EOS ----------------
gzip -f "${PREFIX}.cat.txt"
xrdfs eoscms.cern.ch mkdir -p "${EOS_BASE}/cat"
xrdcp -f "${PREFIX}.cat.txt.gz" "root://eoscms.cern.ch//${EOS_BASE}/cat/${PREFIX}.cat.txt.gz"
xrdcp -f "${PREFIX}.truth.json" "root://eoscms.cern.ch//${EOS_BASE}/cat/${PREFIX}.truth.json"
for F in $FTHRS; do
    FTAG=$(echo $F | tr '.' 'p')
    xrdfs eoscms.cern.ch mkdir -p "${EOS_BASE}/npz_f${FTAG}"
    for L in sps dpstruth; do
        xrdcp -f "npz_f${FTAG}/partial_v2_${L}_${TAG}.npz" \
            "root://eoscms.cern.ch//${EOS_BASE}/npz_f${FTAG}/partial_v2_${L}_${TAG}.npz"
    done
done

rm -rf gen_zj_truth gen_zj_truth.cc npz_f* "${PREFIX}".* onoff_common.py truth_to_npz.py __pycache__ 2>/dev/null || true
echo "DONE Tag=$TAG Seed=$SEED $(date)"
