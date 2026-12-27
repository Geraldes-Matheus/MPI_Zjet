#!/bin/bash
set -e

MODE=$1
OUTFILE=$2
SEED=$3

echo "========== JOB START =========="
echo "Host: $(hostname)"
echo "Date: $(date)"
echo "Mode: $MODE"
echo "Output file: $OUTFILE"
echo "Working dir: $(pwd)"

# 1. CMSSW environment
echo ""
echo "========== SETTING UP CMSSW ENVIRONMENT =========="
source /cvmfs/cms.cern.ch/cmsset_default.sh
cd /eos/user/m/mgeralde/CMSSW_13_3_3/src
eval `scramv1 runtime -sh`
export PYTHIA8DATA=/cvmfs/cms.cern.ch/el9_amd64_gcc12/external/pythia8/309-f27d87500f74d0150218328b5271e876/share/Pythia8/xmldoc
echo "CMSSW environment OK"
echo "PYTHIA8DATA: $PYTHIA8DATA"

# 2. Voltar ao diretorio de execucao
echo ""
echo "========== SCRATCH DIR =========="
cd $_CONDOR_SCRATCH_DIR
echo "Scratch dir: $(pwd)"
echo "Files present: $(ls -lh)"

# 3. Compilation
echo ""
echo "========== COMPILING =========="
echo "Compiling gen_zjets_prd.cc..."
g++ gen_zjets_prd.cc -o generator \
-I/cvmfs/cms.cern.ch/el9_amd64_gcc12/external/pythia8/309-f27d87500f74d0150218328b5271e876/include \
-I/cvmfs/cms.cern.ch/el9_amd64_gcc12/external/hepmc/2.06.10-db64552c0ab28562be049cf5c3d31c99/include \
-L/cvmfs/cms.cern.ch/el9_amd64_gcc12/external/pythia8/309-f27d87500f74d0150218328b5271e876/lib \
-L/cvmfs/cms.cern.ch/el9_amd64_gcc12/external/hepmc/2.06.10-db64552c0ab28562be049cf5c3d31c99/lib \
-lpythia8 -lHepMC -lHepMCfio -ldl
echo "Compilation OK — binary: $(ls -lh generator)"

# 4. Run
echo ""
echo "========== RUNNING GENERATOR =========="
echo "Starting generator with mode=$MODE, output=$OUTFILE, seed=$SEED"
echo "Time start: $(date)"
./generator $MODE $OUTFILE $SEED
echo "Time end: $(date)"
echo "Generator finished OK"
echo "Output file size: $(ls -lh $OUTFILE)"

if [ "$MODE" == "dps" ]; then
    echo "Truth file size: $(ls -lh ${OUTFILE}.truth.txt)"
fi

# 5. Copy to EOS
echo ""
echo "========== COPYING TO EOS =========="
EOS_BASE="root://eoscms.cern.ch//eos/user/m/mgeralde/mestrado/fakeDPS/data/$MODE"

echo "Destination: $EOS_BASE/$OUTFILE"
xrdcp -f $OUTFILE $EOS_BASE/$OUTFILE
XRDCP_STATUS=$?

if [ "$MODE" == "dps" ]; then
    echo "Destination (truth): $EOS_BASE/${OUTFILE}.truth.txt"
    xrdcp -f ${OUTFILE}.truth.txt $EOS_BASE/${OUTFILE}.truth.txt
    XRDCP_STATUS=$((XRDCP_STATUS + $?))
fi

if [ $XRDCP_STATUS -eq 0 ]; then
    echo "Upload OK — removing local files"
    rm -f $OUTFILE
    [ -f ${OUTFILE}.truth.txt ] && rm -f ${OUTFILE}.truth.txt
    rm -f generator
    echo "Local files removed"
else
    echo "ERROR: xrdcp failed — keeping local files in scratch"
    exit 1
fi

echo ""
echo "========== JOB DONE =========="
echo "Date: $(date)"
echo "Host: $(hostname)"