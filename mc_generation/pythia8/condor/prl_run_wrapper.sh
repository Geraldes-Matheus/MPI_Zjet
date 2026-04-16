#!/bin/bash
set -e

echo "========== JOB START =========="
echo "Host: $(hostname)"
echo "Date: $(date)"
echo "Mode (MPI): $1"
echo "Output file: $2"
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

# 2. Voltar ao diretório de execução
echo ""
echo "========== SCRATCH DIR =========="
cd $_CONDOR_SCRATCH_DIR
echo "Scratch dir: $(pwd)"
echo "Files present: $(ls -lh)"

# 3. Compilation
echo ""
echo "========== COMPILING =========="
echo "Compiling gen_zjets_prl.cc..."
g++ gen_zjets_prl.cc -o generator \
-I/cvmfs/cms.cern.ch/el9_amd64_gcc12/external/pythia8/309-f27d87500f74d0150218328b5271e876/include \
-I/cvmfs/cms.cern.ch/el9_amd64_gcc12/external/hepmc/2.06.10-db64552c0ab28562be049cf5c3d31c99/include \
-L/cvmfs/cms.cern.ch/el9_amd64_gcc12/external/pythia8/309-f27d87500f74d0150218328b5271e876/lib \
-L/cvmfs/cms.cern.ch/el9_amd64_gcc12/external/hepmc/2.06.10-db64552c0ab28562be049cf5c3d31c99/lib \
-lpythia8 -lHepMC -lHepMCfio -ldl
echo "Compilation OK — binary: $(ls -lh generator)"

# 4. Run
echo ""
echo "========== RUNNING GENERATOR =========="
echo "Starting generator with MPI=$1, output=$2, seed=$3"
echo "Time start: $(date)"
./generator $1 $2 $3
echo "Time end: $(date)"
echo "Generator finished OK"
echo "Output file size: $(ls -lh $2)"

# 5. Copy to EOS
echo ""
echo "========== COPYING TO EOS =========="
EOS_PATH="root://eoscms.cern.ch//eos/cms/store/group/phys_smp/ec/mgeralde/MPI/Data/MC_MPI/Pythia8/prl/$1/$2"
echo "Destination: $EOS_PATH"
echo "Uploading..."
xrdcp -f $2 $EOS_PATH

if [ $? -eq 0 ]; then
    echo "Upload OK — removing local file: $2"
    rm -f $2
    rm -f generator
    echo "Local file removed"
else
    echo "ERROR: xrdcp failed — keeping $2 in scratch"
    exit 1
fi

echo ""
echo "========== JOB DONE =========="
echo "Date: $(date)"
echo "Host: $(hostname)"