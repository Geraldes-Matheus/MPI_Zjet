# MC Generation

Pythia8 event generation for Z+jets MPI studies, submitted via HTCondor on lxplus.

## Available Workflows

### 1. Direct Generation with PYTHIA8 (LO)

Uses PYTHIA8 as a full event generator (hard process + shower + hadronization). Suitable for rapid sampling and comparative MPI studies.

|           File         |     Analysis    |     Tune    | Events |
|------------------------|-----------------|-------------|--------|
| `src/gen_zjets_prd.cc` | PRD 93, 054019  | ATLAS A14   |  200k  |
| `src/gen_zjets_prl.cc` | PRL 132, 041901 | Monash 2013 |  200k  |

Both generators produce Z→μμ events with MPI on or off, controlled via
command-line argument: `./gen_zjets_prd <on|off> <output.hepmc> <seed>`

#### How to Submit (lxplus)

```bash
# PRD — MPI on
cd mc_generation/pythia8/condor
# Edit submit_gen_zjets_prd.sub: set arguments = on zjets_prd_mpi_on_$(Process).hepmc $(Process)
condor_submit submit_gen_zjets_prd.sub

# PRD — MPI off
# Edit submit_gen_zjets_prd.sub: set arguments = off zjets_prd_mpi_off_$(Process).hepmc $(Process)
condor_submit submit_gen_zjets_prd.sub

# PRL (same pattern with submit_gen_zjets_prl.sub)
```

### 2. POWHEG (NLO) + PYTHIA8 shower

This workflow produces events with NLO accuracy for Z+jets using POWHEG, then passes the Les Houches Events (LHE) through PYTHIA8 for parton shower, hadronisation, and MPI. A veto is applied to avoid double counting of the hard jet (POWHEG‑PYTHIA8 matching).

#### Steps

1- Gridpack generation (POWHEG)

 - Script: powheg/bin/run_gridpack_master.sh
 - Steering card: powheg/bin/Zj_mll60_120_13TeV_prd.input (Z→μμ, mll 60‑120 GeV)
 - Output: Zj_prd_gridpack.tgz (saved on EOS)

2-  LHE production (POWHEG from gridpack)

- Script: powheg/bin/run_lhe_from_gridpack.sh
- Condor: powheg/jobs/submit_lhe_from_gridpack.sub
- Each job reads the gridpack from EOS, generates 100k LHE events (unique seed), and saves the .lhe file on EOS.

3- Parton shower + hadronisation + MPI (PYTHIA8)

 - Source: pythia8/src/powheg_shower_zjets_prd.cc
 - Compiled executable: powheg_shower_zjets_prd
 - Condor wrapper: pythia8/condor/run_shower_prd.sh and pythia8/condor/submit_shower_prd.sub
 - Reads LHE files from EOS, applies PYTHIA8 with ATLAS A14 tune, MPI on/off, and writes .hepmc output.

#### How to Submit

#### 2.1 Gridpack generation (one‑time)

cd mc_generation/powheg/bin
```bash
    bash run_gridpack_master.sh 1   # Stage 0: compile POWHEG 
    bash run_gridpack_master.sh 2   # Stage 123: NLO grids 
    bash run_gridpack_master.sh 3   # Stage 9: pack tarball 
    bash run_gridpack_master.sh 4   # Save gridpack to EOS + verify
    bash run_gridpack_master.sh 5   # Test gridpack (generate 10 events)
    bash run_gridpack_master.sh status  # Check current DAG/job status
```
 The gridpack is stored on EOS (see data/README.md)

#### 2.2 LHE production (multiple jobs)

cd mc_generation/powheg/jobs

```bash
#Edit submit_lhe_from_gridpack.sub if needed (number of jobs, output directory)
condor_submit submit_lhe_from_gridpack.sub
#Each job creates a .lhe file on EOS.
```

#### 2.3 PYTHIA8 shower (MPI ON/OFF)

```bash
cd mc_generation/pythia8/condor
# Prepare a list of LHE files (one per line) with sample label "on" or "off"
./prepare_lhe_list.sh   # creates file_list_lhe_all.txt
# Submit shower jobs
condor_submit submit_shower_prd.sub
```
The wrapper run_shower_prd.sh reads each LHE file, runs powheg_shower_zjets_prd with the appropriate MPI flag, and uploads the final .hepmc file to EOS.


## Output

Files are written to EOS via `xrdcp` at the end of each job.
See [`../data/README.md`](../data/README.md) for full EOS paths.


