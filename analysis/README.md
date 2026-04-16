# Analysis

Scripts for analyzing Z+jets events, extracting MPI observables (multiplicity, ΔpTrel, ΔS) and producing control plots. The analysis runs in parallel on HTCondor using a split-and-merge pattern.

## Directory Structure
```bash
analysis/
├── Data/ # (reserved for data analysis)
├── MC/ # Monte Carlo analysis
│ ├── bin/ # Executable wrappers
│ │ ├── run_ana_mc_prd.sh # Worker wrapper (calls Python worker)
│ │ ├── run_merge_prd.sh # Merge wrapper (calls Python merge)
│ │ └── sequential_run_analysis.sh # Optional sequential runner
│ ├── jobs/ # Condor submission files
│ │ ├── file_list_all.txt # List of HepMC files (format: on/off <path>)
│ │ ├── submit_worker_prd.sub # Condor submit file for workers
│ │ ├── submit_merge_prd.sub # Condor submit file for merging
│ │ └── sequential_submit_analysis.sub
│ └── src/ # Python analysis scripts
│ ├── common/ # Shared utilities
│ │ ├── ctrl_plots_merge.py
│ │ └── ctrl_plots_worker.py
│ ├── prd/ # PRD analysis (MPI observables)
│ │ ├── ana_zjets_MPIobs_prd.py
│ │ ├── ana_zjets_MPIobs_prd_merge.py
│ │ └── ana_zjets_MPIobs_prd_worker.py
│ └── prl/ # PRL analysis (placeholders)
│ └── ana_zjets_MPIobs_prl.py
└── test/ # Test outputs (logs, partial files)
```

## Available Workflows

### 1. MPI Observables (PRD 93, 054019)

Extracts the three observables defined in the article:

- Jet multiplicity
- ΔpTrel between the two leading jets
- ΔS between the Z boson and the dijet system

Workflow:

1. Worker (ana_zjets_MPIobs_prd_worker.py) processes one HepMC file and saves a partial .npz file.
2. Merge (ana_zjets_MPIobs_prd_merge.py) collects all partial files, combines histograms, and produces the final comparison plot (MPI ON vs OFF).

### 2. Control Plots

Produces standard validation histograms:

- Z mass, pT, rapidity
- Muon pT, eta
- Jet pT, eta, leading/subleading pT
- Jet multiplicity

Workflow:

- Worker: ctrl_plots_worker.py
- Merge: ctrl_plots_merge.py

The merge script normalises histograms correctly:

- Continuous variables: (1/N) dN/dx
- Discrete (n_jets): (1/N) dN

A text box with the applied cuts is added to each plot.

## Running on HTCondor

### Prerequisites

- LCG environment (LCG_106) loaded (/cvmfs/sft.cern.ch/lcg/views/LCG_106/x86_64-el9-gcc13-opt/setup.sh)
- Python packages: pyhepmc, fastjet, vector, numpy, matplotlib

### Submitting Workers

Use submit_worker_prd.sub after editing the file_list_all.txt with lines like:
on /eos/.../file1.hepmc
off /eos/.../file2.hepmc

To submit:

condor_submit -append "MODE=mpi" submit_worker_prd.sub     # for MPI analysis
condor_submit -append "MODE=cplots" submit_worker_prd.sub  # for control plots

The wrapper run_ana_mc_prd.sh passes the mode, sample label, HepMC path, and job ID to the Python worker.

### Merging

After all workers finish:

condor_submit -append "MODE=mpi" submit_merge_prd.sub
condor_submit -append "MODE=cplots" submit_merge_prd.sub

The merge script collects partial .npz files from the respective output directory and generates plots in the results folder.

## Outputs

Partial files:
- analysis/MC/output/partial/ (MPI)
- analysis/MC/output/ctrl_partial/ (control plots)

Final plots:

- MPI: Zjets_MPIobs_ONxOFF_PRD.png
- Control plots: control_plots_<observable>.png

All final plots are also copied to EOS for long-term storage.

## Important Notes

- Normalisation: Control plots are normalised per event after Z selection, with bin-width correction for continuous variables.
- Jet clustering: Uses anti-kT algorithm with R=0.5, only charged particles with |η|<2, pT>20 GeV.
- Event selection: Exactly two opposite-sign muons, pT>20 GeV, |η|<2.5, 60<Mμμ<120 GeV.
- MPI-enhanced region: For the MPI analysis, an additional cut pT(Z)<10 GeV is applied.

## Troubleshooting

- Check Condor logs in analysis/MC/output/logs/.
- Verify that all input HepMC files are accessible via XRootD.
- If missing partial files, re-run only the missing jobs using a custom file list.
- For memory issues, increase request_memory in the .sub file.