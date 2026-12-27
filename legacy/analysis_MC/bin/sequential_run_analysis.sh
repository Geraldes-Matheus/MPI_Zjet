#!/bin/bash
set -e

MODE=$1   # prd or prl

echo "========== ANALYSIS JOB START =========="
echo "Mode: $MODE"
echo "Host: $(hostname)"
echo "Date: $(date)"
echo "Working dir: $(pwd)"

# =========================
# Environment
# =========================
echo "========== SETUP =========="
source /cvmfs/sft.cern.ch/lcg/views/LCG_106/x86_64-el9-gcc13-opt/setup.sh

export PYTHONPATH=/eos/user/m/mgeralde/python_libs:$PYTHONPATH

python3 -c "import pyhepmc, fastjet, vector, numpy, matplotlib; print('imports OK')"

# =========================
# Select script
# =========================
if [ "$MODE" == "prd" ]; then
    SCRIPT="/afs/cern.ch/user/m/mgeralde/MPI_Z+jets/analysis/MC/src/prd/ana_zjets_MPIobs_prd.py"
elif [ "$MODE" == "prl" ]; then
    SCRIPT="/afs/cern.ch/user/m/mgeralde/MPI_Z+jets/analysis/MC/src/prl/ana_zjets_MPIobs_prl.py"
else
    echo "ERROR: invalid mode ($MODE)"
    exit 1
fi

echo "Running script: $SCRIPT"

# =========================
# Run analysis
# =========================
python3 $SCRIPT

echo "Analysis finished"

echo "========== COPYING OUTPUT =========="

EOS_BASE="root://eoscms.cern.ch//eos/cms/store/group/phys_smp/ec/mgeralde/MPI/plots/MC/pythia8/"
AFS_BASE="/afs/cern.ch/user/m/mgeralde/MPI_Z+jets/results/figures"

AFS_TARGET="$AFS_BASE/$MODE"

# Create folder in AFS
mkdir -p $AFS_TARGET

for FILE in $(find . -name "*.png"); do
    [ -f "$FILE" ] || continue

    BASENAME=$(basename "$FILE")

    # =====================
    # EOS
    # =====================
    EOS_TARGET="$EOS_BASE/$MODE/$BASENAME"
    echo "Uploading to EOS: $EOS_TARGET"

    xrdcp -f "$FILE" "$EOS_TARGET"
    if [ $? -ne 0 ]; then
        echo "ERROR uploading to EOS"
        exit 1
    fi

    # =====================
    # AFS
    # =====================
    AFS_FILE="$AFS_TARGET/$BASENAME"
    echo "Copying to AFS: $AFS_FILE"

    cp "$FILE" "$AFS_FILE"
    if [ $? -ne 0 ]; then
        echo "ERROR copying to AFS"
        exit 1
    fi

    # =====================
    # CLEANUP
    # =====================
    echo "Removing local file: $FILE"
    rm -f "$FILE"

done

echo "All outputs copied successfully"

echo ""
echo "========== JOB DONE =========="
echo "Date: $(date)"
echo "Host: $(hostname)"