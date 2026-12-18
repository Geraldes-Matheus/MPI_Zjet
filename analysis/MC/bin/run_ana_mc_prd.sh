#!/bin/bash
# run_ana_mc_prd.sh
# Wrapper executed by HTCondor for parallel analysis jobs.
# Usage: run_ana_mc_prd.sh <mode> <sample_label> <hepmc_path> <process_id>
#
# mode = "mpi"    -> ana_zjets_MPIobs_prd_worker.py (sample_label "on"/"off")
#        "mix"    -> ana_zjets_MPIobs_prd_worker.py (sample_label "mix": HepMC do event mixing)
#        "cplots" -> ctrl_plots_worker.py (maps "on"->"mpi_on", "off"->"mpi_off")

set -e

# =============================================================================
# PARAMETERS (adjust paths to your environment)
# =============================================================================
#AFS_PARTIAL_MPI="/afs/cern.ch/user/m/mgeralde/MPI_Z+jets/analysis/MC/output/partial_PY8only_prd"
AFS_PARTIAL_MPI="/afs/cern.ch/user/m/mgeralde/MPI_Z+jets/analysis/MC/output/partial"
AFS_PARTIAL_MIX="/afs/cern.ch/user/m/mgeralde/MPI_Z+jets/analysis/MC/output/partial_mix_prd"
AFS_PARTIAL_CPLOTS="/afs/cern.ch/user/m/mgeralde/MPI_Z+jets/analysis/MC/output/partial_Cplots"

WORKER_MPI="ana_zjets_MPIobs_prd_worker.py"
WORKER_CPLOTS="ctrl_plots_worker.py"

# =============================================================================
# ARGUMENTS
# =============================================================================
MODE="$1"               # "mpi", "mix" or "cplots"
ORIG_SAMPLE="$2"        # "on"/"off" (mpi, cplots) or "mix" (mix)
HEPMC_EOS="$3"          # full path (without xrootd prefix)
PROCESS_ID="$4"         # integer process id (used in the output name)

if [ -z "$MODE" ] || [ -z "$ORIG_SAMPLE" ] || [ -z "$HEPMC_EOS" ] || [ -z "$PROCESS_ID" ]; then
    echo "ERROR: missing arguments."
    echo "Usage: run_ana_mc_prd.sh <mpi|mix|cplots> <on|off|mix> <hepmc_path> <process_id>"
    exit 1
fi

# -----------------------------------------------------------------------------
# Configuration depending on MODE
# -----------------------------------------------------------------------------
if [ "$MODE" = "mpi" ]; then
    if [ "$ORIG_SAMPLE" != "on" ] && [ "$ORIG_SAMPLE" != "off" ]; then
        echo "ERROR: mode 'mpi' needs sample 'on' or 'off', got '$ORIG_SAMPLE'."; exit 1
    fi
    SAMPLE="$ORIG_SAMPLE"
    AFS_PARTIAL="$AFS_PARTIAL_MPI"
    WORKER_SCRIPT="$WORKER_MPI"
    OUT_PREFIX="partial_prd_${SAMPLE}_${PROCESS_ID}.npz"
elif [ "$MODE" = "mix" ]; then
    if [ "$ORIG_SAMPLE" != "mix" ]; then
        echo "ERROR: mode 'mix' needs sample 'mix', got '$ORIG_SAMPLE'."; exit 1
    fi
    SAMPLE="mix"
    AFS_PARTIAL="$AFS_PARTIAL_MIX"
    WORKER_SCRIPT="$WORKER_MPI"
    OUT_PREFIX="partial_prd_${SAMPLE}_${PROCESS_ID}.npz"
elif [ "$MODE" = "cplots" ]; then
    case "$ORIG_SAMPLE" in
        on)  SAMPLE="mpi_on" ;;
        off) SAMPLE="mpi_off" ;;
        *)   echo "ERROR: unknown sample '$ORIG_SAMPLE' for cplots mode. Use 'on' or 'off'."; exit 1 ;;
    esac
    AFS_PARTIAL="$AFS_PARTIAL_CPLOTS"
    WORKER_SCRIPT="$WORKER_CPLOTS"
    OUT_PREFIX="ctrl_${SAMPLE}_${PROCESS_ID}.npz"
else
    echo "ERROR: unknown mode '$MODE'. Use 'mpi', 'mix' or 'cplots'."
    exit 1
fi

echo "===== ANALYSIS WORKER START ====="
echo "Mode       : $MODE"
echo "Sample     : $SAMPLE (original: $ORIG_SAMPLE)"
echo "File       : $HEPMC_EOS"
echo "Process    : $PROCESS_ID"
echo "Host       : $(hostname)"
echo "Date       : $(date)"

# =============================================================================
# SETUP LCG ENVIRONMENT
# =============================================================================
echo "--- Setup LCG ---"
source /cvmfs/sft.cern.ch/lcg/views/LCG_106/x86_64-el9-gcc13-opt/setup.sh
export PYTHONPATH=/eos/user/m/mgeralde/python_libs:$PYTHONPATH
python3 -c "import pyhepmc, fastjet, vector, numpy; print('imports OK')"

# =============================================================================
# COPY HepMC FILE FROM EOS TO LOCAL SCRATCH
# =============================================================================
HEPMC_XROOTD="root://eoscms.cern.ch/${HEPMC_EOS}"
HEPMC_LOCAL="input.hepmc.gz"

echo "Copying: $HEPMC_XROOTD"
xrdcp -f "$HEPMC_XROOTD" "$HEPMC_LOCAL"
echo "Copied: $(ls -lh $HEPMC_LOCAL)"

# =============================================================================
# RUN THE APPROPRIATE WORKER
# =============================================================================
echo "--- Running worker: $WORKER_SCRIPT ---"
python3 "$WORKER_SCRIPT" "$HEPMC_LOCAL" "$SAMPLE" "$PROCESS_ID"

# =============================================================================
# VERIFY OUTPUT
# =============================================================================
if [ ! -f "$OUT_PREFIX" ]; then
    echo "ERROR: $OUT_PREFIX not generated"
    exit 1
fi
echo "Output: $(ls -lh $OUT_PREFIX)"

# =============================================================================
# SAVE PARTIAL NPZ TO AFS
# =============================================================================
echo "--- Saving partial to AFS ---"
mkdir -p "$AFS_PARTIAL"
cp "$OUT_PREFIX" "$AFS_PARTIAL/$OUT_PREFIX"
echo "Saved to: $AFS_PARTIAL/$OUT_PREFIX"

rm -f "$HEPMC_LOCAL" "$OUT_PREFIX"

echo ""
echo "========== JOB DONE =========="
echo "Date: $(date)"