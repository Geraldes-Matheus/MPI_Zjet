#!/bin/bash
# run_ana_mc_prl.sh
# Wrapper executado pelo HTCondor para análise PRL.
# Uso: run_ana_mc_prl.sh <on|off|mix> <hepmc_path> <process_id>
#   on/off -> partials em partial_PRL      (POWHEG+Pythia8 completo)
#   mix    -> partials em partial_PRL_mix  (HepMC do event mixing)
set -e

#AFS_PARTIAL_ONOFF="/afs/cern.ch/user/m/mgeralde/MPI_Z+jets/analysis/MC/output/py8only_prl"
AFS_PARTIAL_ONOFF="/afs/cern.ch/user/m/mgeralde/MPI_Z+jets/analysis/MC/output/partial_PRL"
AFS_PARTIAL_MIX="/afs/cern.ch/user/m/mgeralde/MPI_Z+jets/analysis/MC/output/partial_PRL_mix"
WORKER_SCRIPT="ana_zjets_PRL_worker.py"

MPI_LABEL="$1"
HEPMC_EOS="$2"
PROCESS_ID="$3"

if [ -z "$MPI_LABEL" ] || [ -z "$HEPMC_EOS" ] || [ -z "$PROCESS_ID" ]; then
    echo "ERRO: argumentos insuficientes."
    echo "Uso: $0 <on|off|mix> <hepmc_path> <process_id>"
    exit 1
fi
if [ "$MPI_LABEL" != "on" ] && [ "$MPI_LABEL" != "off" ] && [ "$MPI_LABEL" != "mix" ]; then
    echo "ERRO: label inválido ('$MPI_LABEL'). Use on, off ou mix."
    exit 1
fi

if [ "$MPI_LABEL" = "mix" ]; then
    AFS_PARTIAL="$AFS_PARTIAL_MIX"
else
    AFS_PARTIAL="$AFS_PARTIAL_ONOFF"
fi

OUT_PREFIX="partial_prl_${MPI_LABEL}_${PROCESS_ID}.npz"
echo "===== PRL ANALYSIS WORKER START ====="
echo "Label: $MPI_LABEL | Arquivo: $HEPMC_EOS | Job: $PROCESS_ID"
date

# =============================================================================
# AMBIENTE LCG
# =============================================================================
echo "--- Setup LCG ---"
source /cvmfs/sft.cern.ch/lcg/views/LCG_106/x86_64-el9-gcc13-opt/setup.sh

# =============================================================================
# BIBLIOTECAS PYTHON DO TARBALL (transferido pelo Condor)
# =============================================================================
echo "--- Configurando bibliotecas Python no EOS ---"
export PYTHONPATH="/eos/user/m/mgeralde/python_libs:$PYTHONPATH"

python3 -c "import pyhepmc, fastjet, vector, numpy; print('imports OK')"

# =============================================================================
# COPIA ARQUIVO HepMC DO EOS
# =============================================================================
HEPMC_XROOTD="root://eoscms.cern.ch/${HEPMC_EOS}"
HEPMC_LOCAL="input.hepmc.gz"

echo "Copiando $HEPMC_XROOTD"
xrdcp -f "$HEPMC_XROOTD" "$HEPMC_LOCAL"
echo "Tamanho: $(ls -lh $HEPMC_LOCAL)"

# =============================================================================
# EXECUTA O WORKER
# =============================================================================
echo "--- Rodando worker ---"
python3 "$WORKER_SCRIPT" "$HEPMC_LOCAL" "$MPI_LABEL" "$PROCESS_ID"

# =============================================================================
# SALVA RESULTADO PARCIAL NO AFS
# =============================================================================
if [ ! -f "$OUT_PREFIX" ]; then
    echo "ERRO: $OUT_PREFIX não gerado"
    exit 1
fi
mkdir -p "$AFS_PARTIAL"
cp "$OUT_PREFIX" "$AFS_PARTIAL/$OUT_PREFIX"
echo "Salvo em $AFS_PARTIAL/$OUT_PREFIX"

rm -f "$HEPMC_LOCAL" "$OUT_PREFIX"

echo "========== JOB CONCLUÍDO =========="
date