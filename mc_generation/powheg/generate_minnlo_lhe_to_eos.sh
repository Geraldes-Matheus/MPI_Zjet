#!/usr/bin/env bash
# Generate LHE events with the CMS POWHEG MiNNLOPS gridpack and copy them to EOS.
# Run this script on lxplus with access to CVMFS and EOS.
set -Eeuo pipefail
umask 0027

# ---- User configuration (can also be overridden through environment variables) ----
GRIDPACK="${GRIDPACK:-/cvmfs/cms.cern.ch/phys_generator/gridpacks/slc6_amd64_gcc700/13TeV/powheg/Vj_NNLOPS/Zj_slc6_amd64_gcc700_CMSSW_10_2_23_ZJToMuMu-suggested-nnpdf31-ncalls-doublefsr-q139-powheg-MiNNLO31-svn3756-ew-rwl6-j200-st2fix-ana-hoppetweights-ymax20.tgz}"
NEVENTS="${NEVENTS:-10}"
SEED="${SEED:-123456}"
NCORES="${NCORES:-1}"

# Dedicated subdirectory to avoid overwriting existing analysis samples.
EOS_DIR="${EOS_DIR:-/eos/cms/store/group/phys_smp/ec/mgeralde/MPI/Data/MC_POWHEG/Zjets/prd/generated_minnlo}"
EOS_MGM="${EOS_MGM:-root://eoscms.cern.ch}"

# Local scratch/work directory; retain logs and output for debugging.
WORK_BASE="${WORK_BASE:-$HOME/MPI_Zjets_LHE}"
RUN_TAG="${RUN_TAG:-minnlo_${NEVENTS}ev_seed${SEED}_$(date +%Y%m%d_%H%M%S)}"
WORKDIR="${WORK_BASE}/${RUN_TAG}"
LOG="${WORKDIR}/generation.log"

die() { echo "ERROR: $*" >&2; exit 1; }

[[ "$NEVENTS" =~ ^[1-9][0-9]*$ ]] || die "NEVENTS must be a positive integer."
[[ "$SEED" =~ ^[1-9][0-9]*$ ]] || die "SEED must be a positive integer."
[[ "$NCORES" =~ ^[1-9][0-9]*$ ]] || die "NCORES must be a positive integer."
[[ -r "$GRIDPACK" ]] || die "Cannot read gridpack: $GRIDPACK (check CVMFS/mount/path)."
command -v xrdcp >/dev/null 2>&1 || die "xrdcp not found. Run on lxplus with the CMS environment."
command -v xrdfs >/dev/null 2>&1 || die "xrdfs not found. Run on lxplus with the CMS environment."

mkdir -p "$WORKDIR"
echo "Work directory: $WORKDIR"
echo "Gridpack:       $GRIDPACK"
echo "Events:         $NEVENTS"
echo "Seed:           $SEED"
echo "Cores:          $NCORES"
echo "EOS directory:  $EOS_DIR"
echo "Log:            $LOG"

# Unpack into a private run directory; never edit the original gridpack.
mkdir -p "$WORKDIR/gridpack"
tar -xzf "$GRIDPACK" -C "$WORKDIR/gridpack"
cd "$WORKDIR/gridpack"

[[ -f runcmsgrid.sh ]] || die "runcmsgrid.sh not found after extracting the gridpack."
chmod u+x runcmsgrid.sh

# The standard CMS gridpack interface is: number of events, random seed, number of cores.
# The third argument is passed as NCORES; confirm against this gridpack's script if needed.
set +e
./runcmsgrid.sh "$NEVENTS" "$SEED" "$NCORES" 2>&1 | tee "$LOG"
status=${PIPESTATUS[0]}
set -e
[[ "$status" -eq 0 ]] || die "Gridpack generation failed with exit code $status. See $LOG."

# Find the generated LHE (gridpacks commonly use cmsgrid_final.lhe).
LHE=""
for candidate in cmsgrid_final.lhe cmsgrid_final.lhe.gz; do
  if [[ -s "$candidate" ]]; then LHE="$candidate"; break; fi
done
[[ -n "$LHE" ]] || die "No non-empty cmsgrid_final.lhe[.gz] found. Inspect $WORKDIR and $LOG."

# Basic integrity check for plain-text LHE.
if [[ "$LHE" == *.gz ]]; then
  gzip -t "$LHE" || die "Generated gzip file failed integrity check."
  EVENT_COUNT="$(zgrep -c '<event>' "$LHE" || true)"
else
  grep -q '<LesHouchesEvents' "$LHE" || die "Output does not look like an LHE file."
  EVENT_COUNT="$(grep -c '<event>' "$LHE" || true)"
fi
[[ "${EVENT_COUNT:-0}" -gt 0 ]] || die "No <event> blocks found in $LHE."

# Refuse to overwrite an existing EOS file.
EOS_REL="${EOS_DIR#/eos/cms}"
[[ "$EOS_REL" != "$EOS_DIR" ]] || die "EOS_DIR must be below /eos/cms, got: $EOS_DIR"
EOS_REMOTE="${EOS_MGM}//eos/cms${EOS_REL}"
EOS_FILE="${EOS_REMOTE}/$(basename "$LHE" .gz)_${RUN_TAG}.gz"

# Create EOS directory and upload a gzip-compressed copy with a unique run tag.
xrdfs "$EOS_MGM" mkdir -p "${EOS_REL}" || die "Could not create EOS directory: $EOS_DIR"
if [[ "$LHE" == *.gz ]]; then
  UPLOAD_SOURCE="$LHE"
else
  gzip -c "$LHE" > "${WORKDIR}/$(basename "$LHE").gz"
  UPLOAD_SOURCE="${WORKDIR}/$(basename "$LHE").gz"
fi

xrdcp --nopbar --cksum adler32 "$UPLOAD_SOURCE" "$EOS_FILE" || die "xrdcp upload failed."
echo
echo "Generation completed."
echo "LHE events counted: $EVENT_COUNT"
echo "Local output:       $WORKDIR/$LHE"
echo "EOS output:         $EOS_FILE"
echo "Log:                $LOG"
