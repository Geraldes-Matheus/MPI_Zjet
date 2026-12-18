#!/bin/bash
# =============================================================================
# run_lhe_from_gridpack.sh
# Generates LHE events from the pre-compiled POWHEG gridpack.
# Each job generates NEVENTS events with a unique seed and sends the LHE to EOS.
#
# Arguments:
#   $1 = PROCESS_ID  : Condor $(Process) (0-99..), used as seed and name
#
# The gridpack already contains:
#   - pwhg_main compiled for el9
#   - pwggrids.dat (pre-calculated integration grids)
#   - pwgubound.dat (pre-calculated upper bound)
#   - powheg.input (steering card template)
#   - runcmsgrid.sh (official CMS script to generate LHE)
#
# =============================================================================

set -e

PROCESS_ID=$1

if [ -z "$PROCESS_ID" ]; then
    echo "ERROR: PROCESS_ID not provided"
    echo "Usage: $0 <process_id>"
    exit 1
fi

echo "========== LHE GENERATION FROM GRIDPACK =========="
echo "Process ID : $PROCESS_ID"
echo "Host       : $(hostname)"
echo "Date       : $(date)"
echo "Scratch    : $(pwd)"

# =============================================================================
# Configuration
# =============================================================================
GRIDPACK_NAME="Zj_prd_gridpack.tgz"
GRIDPACK_EOS="root://eoscms.cern.ch//eos/cms/store/group/phys_smp/ec/mgeralde/MPI/Data/MC_POWHEG/Zjets/prd/gridpack/${GRIDPACK_NAME}"

EOS_LHE="root://eoscms.cern.ch//eos/cms/store/group/phys_smp/ec/mgeralde/MPI/Data/MC_POWHEG/Zjets/prd/lhe"
CMSSW_BASE_DIR="/afs/cern.ch/user/m/mgeralde/CMSSW_13_3_3/src"

# Number of events per job
NEVENTS=10000

# Unique seed per job
SEED=$((12345 + 10000 * PROCESS_ID))

echo "Gridpack   : $GRIDPACK_EOS"
echo "EOS LHE    : $EOS_LHE"
echo "Nevents    : $NEVENTS"
echo "Seed       : $SEED"

# =============================================================================
# STEP 1: Setup CMSSW
# =============================================================================
echo ""
echo "=== Setup CMSSW ==="
source /cvmfs/cms.cern.ch/cmsset_default.sh
export SCRAM_ARCH=el9_amd64_gcc12
cd $CMSSW_BASE_DIR
eval $(scramv1 runtime -sh)
cd -
echo "CMSSW OK: $CMSSW_VERSION"

# =============================================================================
# STEP 2: Copy and unpack the gridpack
# =============================================================================
echo ""
echo "=== Copying gridpack from EOS ==="
GRIDPACK_LOCAL="gridpack.tgz"

xrdcp -f "$GRIDPACK_EOS" "$GRIDPACK_LOCAL"
echo "Gridpack copied: $(ls -lh $GRIDPACK_LOCAL)"

echo "Unpacking..."
tar xzf "$GRIDPACK_LOCAL"
rm -f "$GRIDPACK_LOCAL"

# Verify critical content
echo "Checking gridpack contents..."
for f in pwhg_main runcmsgrid.sh powheg.input pwggrid.dat pwgubound.dat; do
    if [ ! -f "$f" ]; then
        echo "ERROR: $f not found in gridpack!"
        ls -la
        exit 1
    fi
done
echo "All critical files present"
# Should show: pwhg_main  runcmsgrid.sh  powheg.input  pwggrids.dat  ...

# Verify that powheg.input has the correct placeholders
if ! grep -q "NEVENTS" powheg.input; then
    echo "ERROR: powheg.input does not have the NEVENTS placeholder"
    echo "The gridpack might have been generated with the wrong steering card"
    grep -E "numevts|iseed" powheg.input
    exit 1
fi

if ! grep -q "SEED" powheg.input; then
    echo "ERROR: powheg.input does not have the SEED placeholder"
    exit 1
fi

# Verify that the process uses the correct Z+jet parameters
echo "Process parameters in the gridpack:"
grep -E "vectorboson|leptonid|zmass|mllmin|mllmax|bornktmin|lhans1" powheg.input

# =============================================================================
# STEP 3: Generate LHE events using runcmsgrid.sh
# runcmsgrid.sh replaces NEVENTS and SEED in powheg.input and runs pwhg_main
# Output: cmsgrid_final.lhe
# =============================================================================
echo ""
echo "=== Generating LHE events ==="
echo "Start: $(date)"

# runcmsgrid.sh <nEvents> <seed> <nCores>
./runcmsgrid.sh $NEVENTS $SEED 1

echo "End generation: $(date)"

LHE_FILE="cmsgrid_final.lhe"

if [ ! -f "$LHE_FILE" ]; then
    echo "ERROR: LHE file not found!"
    ls -lh
    exit 1
fi

echo "LHE generated: $LHE_FILE"
grep -c "<event>" $LHE_FILE || true

# =============================================================================
# STEP 4: Verify that the LHE was generated in the CWD
# =============================================================================
echo ""
echo "=== Verifying LHE ==="

if [ ! -f "cmsgrid_final.lhe" ]; then
    echo "ERROR: cmsgrid_final.lhe not found in CWD!"
    echo "Searching elsewhere..."
    find . -name "*.lhe" 2>/dev/null
    echo "--- Full CWD ---"
    ls -lh
    exit 1
fi

echo "LHE found: $(ls -lh cmsgrid_final.lhe)"

N_EVENTS=$(grep -c "</event>" cmsgrid_final.lhe)
echo "Events: $N_EVENTS"

if [ "$N_EVENTS" -eq 0 ]; then
    echo "ERROR: LHE has no events!"
    exit 1
fi

# NLO cross section
echo "NLO cross section:"
grep -A3 "<init>" cmsgrid_final.lhe | head -4

# =============================================================================
# STEP 5: Transfer to EOS
# =============================================================================
echo ""
echo "=== Transferring to EOS ==="

LHE_NAME="zj_zmumu_prd_NLO_${NEVENTS}evts_${PROCESS_ID}.lhe"
cp cmsgrid_final.lhe "$LHE_NAME"

xrdcp -f "$LHE_NAME" "${EOS_LHE}/${LHE_NAME}"
echo "Transferred: ${EOS_LHE}/${LHE_NAME}"

# Confirm size on EOS
EOS_PATH="/eos/cms/store/group/phys_smp/ec/mgeralde/MPI/Data/MC_POWHEG/Zjets/prd/lhe/${LHE_NAME}"
EOS_SIZE=$(xrdfs eoscms.cern.ch stat "$EOS_PATH" 2>/dev/null | grep "Size:" | awk '{print $2}' || echo "0")
LOCAL_SIZE=$(wc -c < "$LHE_NAME")
echo "Local size  : $LOCAL_SIZE bytes"
echo "EOS size    : $EOS_SIZE bytes"

# =============================================================================
# CLEANUP
# =============================================================================
rm -f "$LHE_NAME" cmsgrid_final.lhe 2>/dev/null || true
rm -rf powhegbox_Zj/ old_powhegbox_Zj/ CMSSW_*/ 2>/dev/null || true

echo ""
echo "========== DONE =========="
echo "Process ID : $PROCESS_ID"
echo "Events     : $N_EVENTS"
echo "EOS        : ${EOS_LHE}/${LHE_NAME}"
echo "Date       : $(date)"