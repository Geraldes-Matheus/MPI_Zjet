#!/bin/bash
# Argumentos: $1=INFILE  $2=LABEL (onA|onB|off|sh)  $3=TAG
set -e
INFILE=$1; LABEL=$2; TAG=$3

echo "--- Setup LCG ---"
source /cvmfs/sft.cern.ch/lcg/views/LCG_106/x86_64-el9-gcc13-opt/setup.sh
export PYTHONPATH=$PYTHONPATH:/eos/user/m/mgeralde/python_libs
python3 -c "import pyhepmc, fastjet, vector, numpy; print('imports OK')"

ANA_SRC="/afs/cern.ch/user/m/mgeralde/MPI_Z+jets/mc_generation/test"   # onoff_common.py e verify_truth.py (versao NOVA)
EOS_OUT="/eos/cms/store/group/phys_smp/ec/mgeralde/MPI/Data/MC_MPI/Pythia8/truth/verify"

echo "Host=$(hostname) Date=$(date) LABEL=$LABEL TAG=$TAG"
echo "IN=$INFILE"

# NOVO: nao reprocessar se ja existe no EOS
if xrdfs eoscms.cern.ch stat "${EOS_OUT}/verify_${LABEL}_${TAG}.npz" >/dev/null 2>&1; then
    echo "Ja existe no EOS: verify_${LABEL}_${TAG}.npz -- pulando"; exit 0
fi

cp "$ANA_SRC/onoff_common.py" "$ANA_SRC/verify_truth.py" .

# on* usa o status 33 nativo; sh e off usam o padrao (77; off nao tem partons marcados)
EXTRA=""
case "$LABEL" in on*) EXTRA="--mpi-status 33" ;; esac

xrdcp -f "root://eoscms.cern.ch/${INFILE}" in.hepmc.gz
gzip -t in.hepmc.gz || { echo "ERRO: gz corrompido"; exit 1; }
echo "Lido: $(ls -lh in.hepmc.gz | awk '{print $5}')   Inicio extract: $(date)"

python3 verify_truth.py extract in.hepmc.gz "$LABEL" "$TAG" out $EXTRA
echo "Fim extract: $(date)"
[ -s "out/verify_${LABEL}_${TAG}.npz" ] || { echo "ERRO: npz nao gerado"; exit 1; }

# NOVO: checagem do SecondHard (partons do 2o processo e corte de pT)
if [ "$LABEL" = "sh" ]; then
  python3 -c "
import numpy as np, sys
z = np.load('out/verify_${LABEL}_${TAG}.npz')
n, nr = int(z['n_with77']), int(z['n_read'])
h = z['pt77h']
print(f'SH: eventos com partons 77 = {n}/{nr};  partons 77 com pT<20: {int(h[:10].sum())}  pT>=20: {int(h[10:].sum())}')
sys.exit(0 if n > 0 else 1)" || { echo "ERRO: SH sem partons status 77 -- gerado com o gerador antigo?"; exit 1; }
fi

xrdfs eoscms.cern.ch mkdir -p "$EOS_OUT" || true
xrdcp -f "out/verify_${LABEL}_${TAG}.npz" "root://eoscms.cern.ch//${EOS_OUT}/verify_${LABEL}_${TAG}.npz"
rm -rf in.hepmc.gz out onoff_common.py verify_truth.py __pycache__
echo "DONE $LABEL $TAG"