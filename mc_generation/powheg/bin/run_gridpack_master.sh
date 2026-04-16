#!/bin/bash
# =============================================================================
# run_gridpack_master.sh
# Manager for the POWHEG gridpack generation pipeline for Z+jets NLO.
# Runs the genproductions scripts (on EOS) from AFS.
#
# Usage:
#   bash run_gridpack_master.sh 1   # Stage 0: compile POWHEG 
#   bash run_gridpack_master.sh 2   # Stage 123: NLO grids 
#   bash run_gridpack_master.sh 3   # Stage 9: pack tarball 
#   bash run_gridpack_master.sh 4   # Save gridpack to EOS + verify
#   bash run_gridpack_master.sh 5   # Test gridpack (generate 10 events)
#   bash run_gridpack_master.sh status  # Check current DAG/job status
# =============================================================================

# =============================================================================
# CONFIGURATION — adjust if paths change
# =============================================================================

set -e
set -o pipefail

# POWHEG (genproductions) is on EOS
POWHEG_SRC="/afs/cern.ch/user/m/mgeralde/CMSSW_13_3_3/src/genproductions/bin/Powheg"

# CMSSW is also on EOS
CMSSW_SRC="/afs/cern.ch/user/m/mgeralde/CMSSW_13_3_3/src"

# Original steering card (with placeholders NEVENTS and SEED)
MY_CARD="/afs/cern.ch/user/m/mgeralde/MPI_Z+jets/mc_generation/powheg/bin/Zj_mll60_120_13TeV_prd.input"

# Temporary card with real values (needed for compilation)
TEMP_CARD="/tmp/Zj_prd_$(whoami)_compile.input"

# Log directory
LOG_DIR="/afs/cern.ch/user/m/mgeralde/MPI_Z+jets/mc_generation/powheg/output/logs/gridpack"

# Process and POWHEG working directory name
PROCESS="Zj"
FOLDER="Zj_prd"

# EOS: where to save the final gridpack
EOS_GRIDPACK="root://eoscms.cern.ch//eos/cms/store/group/phys_smp/ec/mgeralde/MPI/Data/MC_POWHEG/Zjets/prd/gridpack"
EOS_GRIDPACK_FS="/eos/cms/store/group/phys_smp/ec/mgeralde/MPI/Data/MC_POWHEG/Zjets/prd/gridpack"

# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

setup_environment() {
    echo "=== Setting up CMSSW environment ==="
    echo "CMSSW src : $CMSSW_SRC"
    echo "POWHEG src: $POWHEG_SRC"

    source /cvmfs/cms.cern.ch/cmsset_default.sh
    export SCRAM_ARCH=el9_amd64_gcc12

    # CMSSW is on EOS
    cd $CMSSW_SRC
    eval `scram runtime -sh`
    echo "CMSSW OK: $CMSSW_VERSION"

    # Go to POWHEG folder
    cd $POWHEG_SRC
    echo "CWD: $(pwd)"

    # Create log directories
    mkdir -p $LOG_DIR
}

prepare_temp_card() {
    
    echo "=== Preparing steering card ==="

    if [ ! -f "$MY_CARD" ]; then
        echo "ERROR: steering card not found: $MY_CARD"
        exit 1
    fi

    # Verify that there are no "--" (breaks LHE XML)
    if grep -q "\-\-" "$MY_CARD"; then
        echo "ERROR: steering card contains '--' which invalidates LHE XML"
        echo "Problematic lines:"
        grep -n "\-\-" "$MY_CARD"
        exit 1
    fi

    # Replace placeholders with fixed values for compilation
    sed -e 's/NEVENTS/10/g' -e 's/SEED/1234/g' "$MY_CARD" > "$TEMP_CARD"

    echo "Card prepared: $TEMP_CARD"
    echo "Process parameters:"
    grep -E "^zmass|^vectorboson|^leptonid|^mllmin|^mllmax|^bornktmin|^lhans1" "$TEMP_CARD"
}

find_gridpack_tgz() {
    # First try the old pattern (FOLDER_PROCESS_*)
    local tgz=$(ls ${POWHEG_SRC}/${FOLDER}_${PROCESS}_*.tgz 2>/dev/null | head -1)
    if [ -n "$tgz" ]; then
        echo "$tgz"
        return
    fi
    # Try the new pattern: PROCESS_ARCH_CMSSW_FOLDER.tgz
    ls ${POWHEG_SRC}/${PROCESS}_${SCRAM_ARCH}_${CMSSW_VERSION}_${FOLDER}.tgz 2>/dev/null | head -1
}

# =============================================================================
# MAIN COMMANDS
# =============================================================================

case "$1" in

# ---------------------------------------------------------------------------
# STEP 1: Stage 0 — Compile POWHEG BOX for the Zj process
# Output: ${FOLDER}/pwhg_main
# ---------------------------------------------------------------------------
1)
    setup_environment
    prepare_temp_card

    echo ""
    echo "=== STEP 1: Stage 0 — Compiling POWHEG ==="
    echo "Process : $PROCESS"
    echo "Folder  : $FOLDER"
    echo "Card    : $TEMP_CARD"
    echo ""

    python3 ./run_pwg_condor.py \
        -p 0 \
        -i "$TEMP_CARD" \
        -m $PROCESS \
        -f $FOLDER \
        -q longlunch \
        -d 1

    echo ""
    echo "=== VERIFICATION ==="
    if [ -f "${FOLDER}/pwhg_main" ]; then
        echo "OK: pwhg_main compiled"
        ls -lh "${FOLDER}/pwhg_main"
    else
        echo "PENDING: pwhg_main does not exist yet (job on Condor)"
        echo "Check with: condor_q"
        echo "When finished, run: bash $0 2"
    fi
    ;;

# ---------------------------------------------------------------------------
# STEP 2: Stage 123 — Compute NLO integration grids in parallel
# Output: ${FOLDER}/pwggrid.dat, pwgubound-00*.dat
# Prerequisite: pwhg_main must exist (step 1 completed)
# ---------------------------------------------------------------------------
2)
    setup_environment
    prepare_temp_card

    echo ""
    echo "=== STEP 2: Stage 123 — Computing NLO grids ==="

    # Check prerequisite
    if [ ! -f "${FOLDER}/pwhg_main" ]; then
        echo "ERROR: pwhg_main not found in ${FOLDER}/"
        echo "First run: bash $0 1"
        exit 1
    fi

    echo "pwhg_main OK: $(ls -lh ${FOLDER}/pwhg_main)"
    echo ""
    echo "Submitting 10 parallel jobs to compute grids..."
    echo "Stage 1 and 2: longlunch (~2h each)"
    echo "Stage 3 (merge): tomorrow (~24h, conservative)"
    echo ""

    python3 ./run_pwg_parallel_condor.py \
        -i "$TEMP_CARD" \
        -p 123 \
        -m $PROCESS \
        -f $FOLDER \
        -q 1:workday,2:workday,3:tomorrow \
        -j 10

    echo ""
    echo "=== JOBS SUBMITTED ==="
    echo "Monitor with:"
    echo "  condor_q -dag"
    echo "  tail -f ${POWHEG_SRC}/${FOLDER}/*.dagman.out"
    echo ""
    echo "When all finish, run: bash $0 3"
    ;;

# ---------------------------------------------------------------------------
# STEP 3: Stage 9 — Pack the gridpack tarball
# Output: FOLDER_PROCESS_ARCH_CMSSW.tgz
# Prerequisite: grids computed (step 2 completed)
# ---------------------------------------------------------------------------
3)
    setup_environment
    prepare_temp_card

    echo ""
    echo "=== STEP 3: Stage 9 — Packing gridpack ==="

    cd ${FOLDER}
    if [ ! -f "pwggrid.dat" ]; then
        echo "WARNING: pwggrid.dat not found. Consolidating fragments..."
        cat pwggrid-*.dat > pwggrid.dat 2>/dev/null && echo "OK: pwggrid.dat created"
        cat pwgubound-*.dat > pwgubound.dat 2>/dev/null && echo "OK: pwgubound.dat created"
    else
        echo "OK: pwggrid.dat already exists"
    fi
    cd ..
    
    # Check prerequisites
    if [ ! -f "${FOLDER}/pwhg_main" ]; then
        echo "ERROR: pwhg_main not found. Run step 1 first."
        exit 1
    fi

    N_UBOUND=$(ls ${FOLDER}/pwgubound-00*.dat 2>/dev/null | wc -l)
    if [ "$N_UBOUND" -eq 0 ]; then
        echo "ERROR: no pwgubound-*.dat found in ${FOLDER}/"
        echo "Run step 2 and wait for jobs to finish."
        exit 1
    fi
    echo "OK: $N_UBOUND pwgubound files found"

    if [ ! -f "${FOLDER}/pwggrid.dat" ]; then
        echo "ERROR: pwggrid.dat not found. Stage 3 (merge) may not have finished."
        echo "Check: condor_q -dag"
        exit 1
    fi
    echo "OK: pwggrid.dat exists"

    # Pack
    python3 ./run_pwg_condor.py \
        -p 9 \
        -i "$TEMP_CARD" \
        -m $PROCESS \
        -f $FOLDER \
        -d 1

    echo ""
    echo "=== VERIFICATION ==="
    GRIDPACK=$(find_gridpack_tgz)
    if [ -n "$GRIDPACK" ]; then
        echo "OK: gridpack generated"
        ls -lh "$GRIDPACK"
        echo ""
        echo "Next step: bash $0 4"
    else
        echo "ERROR: tarball not found"
        ls ${POWHEG_SRC}/*.tgz 2>/dev/null || echo "(no .tgz in folder)"
    fi
    ;;

# ---------------------------------------------------------------------------
# STEP 4: Save the gridpack to EOS
# Prerequisite: tarball generated (step 3 completed)
# ---------------------------------------------------------------------------
4)
    echo ""
    echo "=== STEP 4: Saving gridpack to EOS ==="

    GRIDPACK=$(find_gridpack_tgz)
    if [ -z "$GRIDPACK" ]; then
        echo "ERROR: tarball not found in $POWHEG_SRC"
        echo "Run step 3 first."
        exit 1
    fi

    echo "Local gridpack: $(ls -lh $GRIDPACK)"
    echo "EOS destination: ${EOS_GRIDPACK}/Zj_prd_gridpack.tgz"

    # Create EOS folder if it doesn't exist
    xrdfs eoscms.cern.ch mkdir -p "$EOS_GRIDPACK_FS" 2>/dev/null || true

    # Upload
    xrdcp -f "$GRIDPACK" "${EOS_GRIDPACK}/Zj_prd_gridpack.tgz"

    # Verify
    EOS_SIZE=$(xrdfs eoscms.cern.ch stat "${EOS_GRIDPACK_FS}/Zj_prd_gridpack.tgz" 2>/dev/null | grep "Size:" | awk '{print $2}' || echo "0")
    LOCAL_SIZE=$(wc -c < "$GRIDPACK")
    echo "Local size  : $LOCAL_SIZE bytes"
    echo "EOS size    : $EOS_SIZE bytes"

    if [ "$EOS_SIZE" -eq "$LOCAL_SIZE" ] 2>/dev/null; then
        echo "OK: upload confirmed"
        echo ""
        echo "Next step: bash $0 5  (test the gridpack)"
    else
        echo "WARNING: sizes differ — check the upload"
    fi
    ;;

# ---------------------------------------------------------------------------
# STEP 5: Test the gridpack (generate 10 test events)
# Checks: xmllint, number of events, LHE structure
# ---------------------------------------------------------------------------
5)
    echo ""
    echo "=== STEP 5: Testing gridpack ==="

    # Verify that the gridpack is on EOS
    if ! xrdfs eoscms.cern.ch stat "${EOS_GRIDPACK_FS}/Zj_prd_gridpack.tgz" &>/dev/null; then
        echo "ERROR: gridpack not found on EOS"
        echo "Run step 4 first."
        exit 1
    fi

    TESTDIR="/tmp/test_gridpack_$(whoami)_$$"
    mkdir -p "$TESTDIR"
    cd "$TESTDIR"
    echo "Test directory: $TESTDIR"

    # Copy and extract gridpack
    echo "Copying gridpack from EOS..."
    xrdcp -f "${EOS_GRIDPACK}/Zj_prd_gridpack.tgz" gridpack.tgz
    tar xzf gridpack.tgz
    rm -f gridpack.tgz
    echo "Contents:"
    ls -lh | grep -v "^total"

    # Setup CMSSW
    source /cvmfs/cms.cern.ch/cmsset_default.sh
    export SCRAM_ARCH=el9_amd64_gcc12
    cd $CMSSW_SRC && eval `scram runtime -sh` && cd "$TESTDIR"

    # Generate 10 test events
    echo ""
    echo "Generating 10 test events..."
    ./runcmsgrid.sh 10 42 1

    # Checks
    echo ""
    echo "=== CHECKS ==="

    if [ ! -f "cmsgrid_final.lhe" ]; then
        echo "ERROR: cmsgrid_final.lhe not generated!"
        exit 1
    fi
    echo "OK: cmsgrid_final.lhe generated ($(ls -lh cmsgrid_final.lhe | awk '{print $5}'))"

    N=$(grep -c "</event>" cmsgrid_final.lhe)
    echo "OK: $N events generated"

    xmllint --stream --noout cmsgrid_final.lhe 2>&1
    if [ $? -eq 0 ]; then
        echo "OK: XML valid (xmllint passed)"
    else
        echo "ERROR: XML invalid!"
        exit 1
    fi

    # Show structure of one event
    echo ""
    echo "First event (particle structure):"
    sed -n '/<event>/,/<\/event>/p' cmsgrid_final.lhe | head -20

    # Cleanup
    cd /tmp
    rm -rf "$TESTDIR"

    echo ""
    echo "=== GRIDPACK OK ==="
    echo "Ready to generate LHE in production."
    echo "Next step: condor_submit submit_lhe_from_gridpack.sub"
    ;;

# ---------------------------------------------------------------------------
# STATUS: Check the current state of the pipeline
# ---------------------------------------------------------------------------
status)
    set +e
    set +o pipefail
    echo ""
    echo "=== PIPELINE STATUS ==="

    # CMSSW
    echo ""
    echo "--- CMSSW ---"
    if [ -d "$CMSSW_SRC" ]; then
        echo "OK: $CMSSW_SRC"
    else
        echo "MISSING: $CMSSW_SRC"
    fi

    # genproductions
    echo ""
    echo "--- genproductions ---"
    if [ -f "${POWHEG_SRC}/run_pwg_condor.py" ]; then
        echo "OK: $POWHEG_SRC"
    else
        echo "MISSING: $POWHEG_SRC"
    fi

    # Steering card
    echo ""
    echo "--- Steering card ---"
    if [ -f "$MY_CARD" ]; then
        echo "OK: $MY_CARD"
        grep -E "^zmass|^vectorboson|^leptonid|^lhans1|^bornktmin" "$MY_CARD"
    else
        echo "MISSING: $MY_CARD"
    fi

    # Step 1: pwhg_main
    echo ""
    echo "--- Step 1: pwhg_main ---"
    if [ -f "${POWHEG_SRC}/${FOLDER}/pwhg_main" ]; then
        echo "OK: $(ls -lh ${POWHEG_SRC}/${FOLDER}/pwhg_main)"
    else
        echo "PENDING: ${POWHEG_SRC}/${FOLDER}/pwhg_main does not exist"
    fi

    # Step 2: grids and bounds
    echo ""
    echo "--- Step 2: Grids and Upper Bounds (NLO) ---"
    
    # Count grid fragments (Stage 1 and 2)
    N_GRIDS=$(ls ${POWHEG_SRC}/${FOLDER}/pwggrid-00*.dat 2>/dev/null | wc -l)
    if [ "$N_GRIDS" -gt 0 ]; then
        echo "Grids (parts)   : $N_GRIDS / 10"
    else
        echo "Grids (parts)   : PENDING (Stage 1-2 not started)"
    fi

    # Count upper bound fragments (Stage 3)
    N_UBOUND=$(ls ${POWHEG_SRC}/${FOLDER}/pwgubound-00*.dat 2>/dev/null | wc -l)
    if [ "$N_UBOUND" -gt 0 ]; then
        echo "Bounds (parts)  : $N_UBOUND / 10"
    else
        echo "Bounds (parts)  : PENDING (Stage 3 not started)"
    fi

    # Check consolidated files (post-merge)
    echo ""
    if [ -f "${POWHEG_SRC}/${FOLDER}/pwggrid.dat" ]; then
        echo "OK: pwggrid.dat (consolidated) exists"
    else
        echo "WARNING: pwggrid.dat missing (merge pending)"
    fi

    if [ -f "${POWHEG_SRC}/${FOLDER}/pwgubound.dat" ]; then
        echo "OK: pwgubound.dat (consolidated) exists"
    else
        echo "WARNING: pwgubound.dat missing (merge pending)"
    fi

    # Step 3: tarball
    echo ""
    echo "--- Step 3: tarball ---"
    GRIDPACK=$(find_gridpack_tgz)
    if [ -n "$GRIDPACK" ]; then
        echo "OK: $(ls -lh $GRIDPACK)"
    else
        echo "PENDING: tarball not generated"
    fi

    # Step 4: EOS gridpack
    echo ""
    echo "--- Step 4: EOS gridpack ---"
    if xrdfs eoscms.cern.ch stat "${EOS_GRIDPACK_FS}/Zj_prd_gridpack.tgz" &>/dev/null; then
        EOS_SIZE=$(xrdfs eoscms.cern.ch stat "${EOS_GRIDPACK_FS}/Zj_prd_gridpack.tgz" 2>/dev/null | grep "Size:" | awk '{print $2}')
        echo "OK: ${EOS_GRIDPACK_FS}/Zj_prd_gridpack.tgz ($EOS_SIZE bytes)"
    else
        echo "PENDING: gridpack not found on EOS"
    fi

    # LHE on EOS
    echo ""
    echo "--- LHE on EOS ---"
    N_LHE=$(xrdfs eoscms.cern.ch ls "/eos/cms/store/group/phys_smp/ec/mgeralde/MPI/Data/MC_POWHEG/Zjets/prd/lhe" 2>/dev/null | grep "\.lhe$" | wc -l)
    echo "LHE generated: $N_LHE / 100"

    # Active Condor jobs
    echo ""
    echo "--- Active Condor jobs ---"
    condor_q 2>/dev/null | tail -3

    echo ""
    echo "=== END STATUS ==="
    ;;

# ---------------------------------------------------------------------------
# HELP
# ---------------------------------------------------------------------------
*)
    echo ""
    echo "============================================================"
    echo "  run_gridpack_master.sh — POWHEG Z+jets NLO Pipeline"
    echo "============================================================"
    echo ""
    # Environment info
    echo "Current environment:"
    echo "  User    : $(whoami)"
    echo "  Host    : $(hostname)"
    echo "  Current directory:"
    pwd
    echo ""
    echo "Usage: bash $0 <step>"
    echo ""
    echo "Available commands:"
    echo ""
    echo "  1       → Stage 0: Compile POWHEG (~30 min)"
    echo "  2       → Stage 123: NLO grids (~2–4h, Condor)"
    echo "  3       → Stage 9: Pack gridpack (~5 min)"
    echo "  4       → Upload to EOS"
    echo "  5       → Test gridpack (10 events)"
    echo "  status  → Show complete pipeline status"
    echo ""
    # Quick checks
    echo "Quick checks:"
    
    [ -d "$CMSSW_SRC" ] && echo "  [OK] CMSSW found" || echo "  [ERROR] CMSSW missing"
    [ -d "$POWHEG_SRC" ] && echo "  [OK] POWHEG found" || echo "  [ERROR] POWHEG missing"
    [ -f "$MY_CARD" ] && echo "  [OK] Steering card found" || echo "  [ERROR] Steering card missing"

    echo ""

    echo "Monitoring:"
    echo "  condor_q -dag"
    echo "  tail -f ${POWHEG_SRC}/${FOLDER}/*.dagman.out"
    echo ""

    echo "Useful tips:"
    echo "  • Run from anywhere using the full path"
    echo "  • Use 'status' frequently"
    echo "  • Logs in: $LOG_DIR"
    echo ""
    exit 1
    ;;

esac