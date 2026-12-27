#!/bin/bash
# run_merge_prd.sh
# Merge partial NPZ files and produce final plots or statistics.
# Usage: run_merge_prd.sh <mode>
#   mode = "mpi"    -> ana_zjets_MPIobs_prd_merge.py (partial_prd_on_*/off_*)
#          "mix"    -> ana_zjets_MPIobs_prd_merge_mix.py (on + off + mix)
#          "cplots" -> ctrl_plots_merge.py
#          "stats"  -> stats_prd.py

set -e

MODE=$1
if [ -z "$MODE" ]; then
    echo "ERROR: missing mode argument. Use 'mpi', 'mix', 'cplots' or 'stats'."
    exit 1
fi

# Directories
NPZ_DIR_MPI="/afs/cern.ch/user/m/mgeralde/MPI_Z+jets/analysis/MC/output/partial_PY8only_prd"
#NPZ_DIR_MPI="/afs/cern.ch/user/m/mgeralde/MPI_Z+jets/analysis/MC/output/partial"
NPZ_DIR_MIX="/afs/cern.ch/user/m/mgeralde/MPI_Z+jets/analysis/MC/output/partial_mix_prd"
NPZ_DIR_CPLOTS="/afs/cern.ch/user/m/mgeralde/MPI_Z+jets/analysis/MC/output/partial_Cplots"
#PLOT_DIR="/afs/cern.ch/user/m/mgeralde/MPI_Z+jets/results/figures/prd/PY8only"
PLOT_DIR="/afs/cern.ch/user/m/mgeralde/MPI_Z+jets/results/figures/prd/mix"
EOS_PLOT_PATH="/eos/cms/store/group/phys_smp/ec/mgeralde/MPI/results/mc/prd"
EOS_PLOT="root://eoscms.cern.ch/${EOS_PLOT_PATH}"

if [ "$MODE" = "mpi" ]; then
    NPZ_DIR="$NPZ_DIR_MPI"
    MERGE_SCRIPT="ana_zjets_MPIobs_prd_merge.py"
    PLOT_OUT="ZJ_ZToMuMu_M60To120GeV_PowhegPythia8_MPIObs_ONxOFF_PRD.png"
    echo "=== MPI merge ==="
elif [ "$MODE" = "mix" ]; then
    NPZ_DIR="$NPZ_DIR_MPI"
    MERGE_SCRIPT="ana_zjets_MPIobs_prd_merge_mix.py"
    echo "=== MIX merge (on x off x mix) ==="
elif [ "$MODE" = "cplots" ]; then
    NPZ_DIR="$NPZ_DIR_CPLOTS"
    MERGE_SCRIPT="ctrl_plots_merge.py"
    PLOT_OUT="control_plots.png"
    echo "=== Control plots merge ==="
elif [ "$MODE" = "stats" ]; then
    NPZ_DIR="$NPZ_DIR_MPI"
    STATS_SCRIPT="stats_prd.py"
    echo "=== Statistics generation ==="
else
    echo "ERROR: unknown mode '$MODE'. Use 'mpi', 'mix', 'cplots' or 'stats'."
    exit 1
fi

echo "Looking for files in: $NPZ_DIR"

# Count files for information
if [ "$MODE" = "mpi" ] || [ "$MODE" = "stats" ] || [ "$MODE" = "mix" ]; then
    N_ON=$(ls $NPZ_DIR/partial_prd_on_*.npz 2>/dev/null | wc -l)
    N_OFF=$(ls $NPZ_DIR/partial_prd_off_*.npz 2>/dev/null | wc -l)
    echo "  MPI ON  : $N_ON files"
    echo "  MPI OFF : $N_OFF files"
    if [ "$N_ON" -eq 0 ] || [ "$N_OFF" -eq 0 ]; then
        echo "ERROR: missing partial files (on/off)."
        exit 1
    fi
    if [ "$MODE" = "mix" ]; then
        N_MIX=$(ls $NPZ_DIR_MIX/partial_prd_mix_*.npz 2>/dev/null | wc -l)
        echo "  MIX     : $N_MIX files ($NPZ_DIR_MIX)"
        if [ "$N_MIX" -eq 0 ]; then
            echo "ERROR: missing partial files for mix."
            exit 1
        fi
    fi
elif [ "$MODE" = "cplots" ]; then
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
export PYTHONPATH=$PYTHONPATH:/eos/user/m/mgeralde/python_libs
python3 -c "import numpy, matplotlib; print('imports OK')"

echo ""
if [ "$MODE" = "mpi" ]; then
    echo "=== Running merge script: $MERGE_SCRIPT ==="
    python3 "$MERGE_SCRIPT" "$NPZ_DIR"

    [ -f "$PLOT_OUT" ] || { echo "ERROR: $PLOT_OUT not generated"; exit 1; }
    echo "Plot generated: $(ls -lh $PLOT_OUT)"

    echo "=== Saving results ==="
    mkdir -p "$PLOT_DIR"

    cp "$PLOT_OUT" "$PLOT_DIR/"
    xrdcp -f "$PLOT_OUT" "${EOS_PLOT}/${PLOT_OUT}"
    echo "  Combined AFS : $PLOT_DIR/$PLOT_OUT"
    echo "  Combined EOS : ${EOS_PLOT}/${PLOT_OUT}"

    INDIV_PATTERN="ZJ_ZToMuMu_*_MPIObs.png"
    if ls ${INDIV_PATTERN} 1> /dev/null 2>&1; then
        cp ${INDIV_PATTERN} "$PLOT_DIR/"
        xrdcp -f ${INDIV_PATTERN} "${EOS_PLOT}/"
        echo "  Individual AFS : $PLOT_DIR/"
        echo "  Individual EOS : ${EOS_PLOT}/"
        rm -f ${INDIV_PATTERN}
    fi

    rm -f "$PLOT_OUT"

elif [ "$MODE" = "mix" ]; then
    echo "=== Running merge script: $MERGE_SCRIPT ==="
    python3 "$MERGE_SCRIPT" "$NPZ_DIR" "$NPZ_DIR_MIX"

    MIX_PATTERN="ZJ_ZToMuMu_MIX_*.png"
    ls ${MIX_PATTERN} 1> /dev/null 2>&1 || { echo "ERROR: no MIX plots generated"; exit 1; }
    [ -f mix_template_fit.txt ] || { echo "ERROR: mix_template_fit.txt not generated"; exit 1; }

    echo "=== Saving results ==="
    mkdir -p "$PLOT_DIR/mix"
    cp ${MIX_PATTERN} mix_template_fit.txt "$PLOT_DIR/mix/"
    echo "  AFS : $PLOT_DIR/mix/"

    xrdfs eoscms.cern.ch mkdir -p "${EOS_PLOT_PATH}/mix" 2>/dev/null || true
    for f in ${MIX_PATTERN} mix_template_fit.txt; do
        xrdcp -f "$f" "${EOS_PLOT}/mix/$f" || echo "Warning: EOS copy failed for $f"
    done
    echo "  EOS : ${EOS_PLOT}/mix/"

    echo ""
    echo "--- Template fit ---"
    cat mix_template_fit.txt
    rm -f ${MIX_PATTERN} mix_template_fit.txt

elif [ "$MODE" = "cplots" ]; then
    echo "=== Running merge script: $MERGE_SCRIPT ==="
    python3 "$MERGE_SCRIPT" "$NPZ_DIR"

    echo "=== Saving control plots ==="
    mkdir -p "$PLOT_DIR/control"
    cp control_plots_*.png "$PLOT_DIR/control/"
    echo "  AFS : $PLOT_DIR/control/"

    xrdcp -r control_plots_*.png "${EOS_PLOT}/control/" 2>/dev/null || echo "Warning: EOS copy failed (maybe directory missing)"
    echo "  EOS : ${EOS_PLOT}/control/"

    rm -f control_plots_*.png

elif [ "$MODE" = "stats" ]; then
    echo "=== Running stats script: $STATS_SCRIPT ==="
    python3 "$STATS_SCRIPT" "$NPZ_DIR"

    STATS_FILE="$NPZ_DIR/statistics_summary.txt"
    if [ ! -f "$STATS_FILE" ]; then
        echo "ERROR: statistics_summary.txt not generated"
        exit 1
    fi
    echo "Statistics file generated: $(ls -lh $STATS_FILE)"

    echo "=== Saving statistics ==="
    STATS_DIR_AFS="/afs/cern.ch/user/m/mgeralde/MPI_Z+jets/results/tables"
    mkdir -p "$STATS_DIR_AFS"
    cp "$STATS_FILE" "$STATS_DIR_AFS/"
    echo "  AFS : $STATS_DIR_AFS/statistics_summary.txt"

    EOS_STATS="root://eoscms.cern.ch//eos/cms/store/group/phys_smp/ec/mgeralde/MPI/results/mc/tables"
    xrdcp -f "$STATS_FILE" "${EOS_STATS}/statistics_summary.txt" 2>/dev/null || echo "Warning: EOS copy failed"
    echo "  EOS : ${EOS_STATS}/statistics_summary.txt"

    rm -f "$STATS_FILE"
fi

echo ""
echo "=== Merge completed for mode: $MODE ==="