#!/bin/bash
# run_merge_prd.sh
# Merge partial NPZ files and produce final plots.
# Usage: run_merge_prd.sh <mode>
#   mode = "mpi"    -> uses ana_zjets_MPIobs_prd_merge.py, expects partial_prd_on_*.npz and partial_prd_off_*.npz
#          "cplots" -> uses ctrl_plots_merge.py, expects ctrl_mpi_on_*.npz and ctrl_mpi_off_*.npz

set -e

MODE=$1
if [ -z "$MODE" ]; then
    echo "ERROR: missing mode argument. Use 'mpi' or 'cplots'."
    exit 1
fi

# Directories
NPZ_DIR_MPI="/afs/cern.ch/user/m/mgeralde/MPI_Z+jets/analysis/MC/output/partial"
NPZ_DIR_CPLOTS="/afs/cern.ch/user/m/mgeralde/MPI_Z+jets/analysis/MC/output/partial"
PLOT_DIR="/afs/cern.ch/user/m/mgeralde/MPI_Z+jets/results/figures/prd"
EOS_PLOT="root://eoscms.cern.ch//eos/cms/store/group/phys_smp/ec/mgeralde/MPI/results/mc/prd"

if [ "$MODE" = "mpi" ]; then
    NPZ_DIR="$NPZ_DIR_MPI"
    MERGE_SCRIPT="ana_zjets_MPIobs_prd_merge.py"
    PLOT_OUT="PHxPY8_parallel_Zjets_MPIobs_ONxOFF_PRD.png"
    echo "=== MPI merge ==="
elif [ "$MODE" = "cplots" ]; then
    NPZ_DIR="$NPZ_DIR_CPLOTS"
    MERGE_SCRIPT="ctrl_plots_merge.py"
    PLOT_OUT="control_plots.png"   # The merge script generates multiple PNGs; we'll just note
    echo "=== Control plots merge ==="
else
    echo "ERROR: unknown mode '$MODE'. Use 'mpi' or 'cplots'."
    exit 1
fi

echo "Looking for NPZ files in: $NPZ_DIR"

# Count files (just for information)
if [ "$MODE" = "mpi" ]; then
    N_ON=$(ls $NPZ_DIR/partial_prd_on_*.npz 2>/dev/null | wc -l)
    N_OFF=$(ls $NPZ_DIR/partial_prd_off_*.npz 2>/dev/null | wc -l)
    echo "  MPI ON  : $N_ON files"
    echo "  MPI OFF : $N_OFF files"
    if [ "$N_ON" -eq 0 ] || [ "$N_OFF" -eq 0 ]; then
        echo "ERROR: missing partial files for MPI mode."
        exit 1
    fi
else
    N_ON=$(ls $NPZ_DIR/ctrl_mpi_on_*.npz 2>/dev/null | wc -l)
    N_OFF=$(ls $NPZ_DIR/ctrl_mpi_off_*.npz 2>/dev/null | wc -l)
    echo "  ctrl MPI ON  : $N_ON files"
    echo "  ctrl MPI OFF : $N_OFF files"
    if [ "$N_ON" -eq 0 ] || [ "$N_OFF" -eq 0 ]; then
        echo "WARNING: one of the samples is missing. The merge script will still run but only one sample may be plotted."
    fi
fi

echo ""
echo "=== Setting up LCG ==="
source /cvmfs/sft.cern.ch/lcg/views/LCG_106/x86_64-el9-gcc13-opt/setup.sh
export PYTHONPATH=/eos/user/m/mgeralde/python_libs:$PYTHONPATH
python3 -c "import numpy, matplotlib; print('imports OK')"

echo ""
echo "=== Running merge script: $MERGE_SCRIPT ==="
python3 "$MERGE_SCRIPT" "$NPZ_DIR"

if [ "$MODE" = "mpi" ]; then
    # For MPI mode, a single PNG is expected
    [ -f "$PLOT_OUT" ] || { echo "ERROR: $PLOT_OUT not generated"; exit 1; }
    echo "Plot generated: $(ls -lh $PLOT_OUT)"
    
    echo "=== Saving results ==="
    mkdir -p "$PLOT_DIR"
    cp "$PLOT_OUT" "$PLOT_DIR/"
    echo "  AFS : $PLOT_DIR/$PLOT_OUT"
    
    xrdcp -f "$PLOT_OUT" "${EOS_PLOT}/${PLOT_OUT}"
    echo "  EOS : ${EOS_PLOT}/${PLOT_OUT}"
    
    rm -f "$PLOT_OUT"
else
    # For control plots, multiple PNGs are generated (e.g., control_plots_z_mass.png, ...)
    # We copy them all to AFS and optionally to EOS.
    echo "=== Saving control plots ==="
    mkdir -p "$PLOT_DIR/control"
    cp control_plots_*.png "$PLOT_DIR/control/"
    echo "  AFS : $PLOT_DIR/control/"
    
    # Optionally copy to EOS (create directory)
    xrdcp -r control_plots_*.png "${EOS_PLOT}/control/" 2>/dev/null || echo "Warning: EOS copy failed (maybe directory missing)"
    echo "  EOS : ${EOS_PLOT}/control/"
    
    rm -f control_plots_*.png
fi

echo ""
echo "=== Merge completed for mode: $MODE ==="