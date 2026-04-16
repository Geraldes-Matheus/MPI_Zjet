# Data

**No data files are stored in this repository.**

All Monte Carlo samples and CMS data files are stored on EOS CMS at CERN.
This document describes all datasets and their locations.

Access requires a valid CERN account with CMS computing rights.

---

## EOS Base Path

```
/eos/cms/store/group/phys_smp/ec/mgeralde/MPI/
```

---

## Monte Carlo Samples

### PRD samples — ATLAS A14 tune
- Generated with `mc_generation/pyhtia8/src/gen_zjets_prd.cc`.  
- Settings: Pythia8 standalone, `Tune:pp = 21` (ATLAS A14 + NNPDF2.3LO), `WeakSingleBoson:ffbar2gmZ`, Z→μμ, √s = 13 TeV.

|    Sample   |                          Path                                |     Events     |
|-------------|--------------------------------------------------------------|----------------|
| PRD MPI on  | `.../Data/MC/Pythia8/prd/on/zjets_prd_mpi_on_{0..9}.hepmc`   | 2M (10 × 200k) |
| PRD MPI off | `.../Data/MC/Pythia8/prd/off/zjets_prd_mpi_off_{0..9}.hepmc` | 2M (10 × 200k) |


### PRL samples — Monash tune

Generated with `mc_generation/pyhtia8/src/gen_zjets_prl.cc`.  
Settings: Pythia8 standalone, `Tune:pp = 14` (Monash 2013 + NNPDF2.3LO), `WeakSingleBoson:ffbar2gmZ`, Z→μμ, √s = 13 TeV.

|    Sample   |                           Path                               |     Events     |
|-------------|--------------------------------------------------------------|----------------|
| PRL MPI on  | `.../Data/MC/Pythia8/prl/on/zjets_prl_mpi_on_{0..9}.hepmc`   | 2M (10 × 200k) |
| PRL MPI off | `.../Data/MC/Pythia8/prl/off/zjets_prl_mpi_off_{0..9}.hepmc` | 2M (10 × 200k) | 

---

## CMS Data

### Run 2017H — Low Pileup

|                     Dataset                 |  Era  |
|---------------------------------------------|-------|
| `/DoubleMuon/Run2017H-17Nov2017-v2/MINIAOD` | 2017H |

The 2017H Low-PU run is ideal for MPI studies because the low pileup (⟨μ⟩ ≈ 2)
minimizes contamination from additional pp interactions in the same bunch crossing,
making MPI identification cleaner.

Processing framework: DasAnalysisSystem (CMS internal).

---

## Access

```bash
# List EOS directory
eos ls /eos/cms/store/group/phys_smp/ec/mgeralde/MPI/

```
