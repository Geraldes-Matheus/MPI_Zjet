# `data/` — Referência de Dados e Armazenamento

Os arquivos pesados de entrada e saída (`.hepmc.gz`, `.lhe.gz`, `.root`, `.parquet`) **não são versionados no Git** e ficam armazenados no EOS (`$EOS_BASE`, configurado em `config/cern.env`).

Consulte [`../docs/datasets_eos.md`](../docs/datasets_eos.md) para a lista completa de amostras MC e o checklist de confirmação dos dados reais do CMS.

---

## Dados Reais CMS (Run 2017H Low-PU — Confirmado via `DAS/0052` e `SS_project`)

Confirmado em `/eos/cms/store/group/phys_smp/ec/DAS/0052/D0_mkNtuples/DPS.json` e nos arquivos em `/eos/user/m/mgeralde/workarea/SS_project/`:

- **Primary Datasets:** `/SingleMuon/`, `/HighEGJet/`, `/LowEGJet/`, `/ZeroBias/` (`Run2017H-09Aug2019_UL2017_LowPU-v1/MINIAOD`).
- **Golden JSON:** `/afs/cern.ch/cms/CAF/CMSCOMM/COMM_DQM/certification/Collisions17/13TeV/Final/Cert_306896-307082_13TeV_PromptReco_Collisions17_JSON_LowPU.txt`.
- **Luminosidade integrada e calibrações:** `L = 219.040602572 /pb`; jatos `AK4PFchs` (`R=4`), JEC `Summer20UL17_RunH_V5_DATA_AK4PFchs.json`, Rochester `RoccoR2017UL.txt`.
- **Contagens reais em `D7_z_all` (`Core!262`, `55/55` exatos, `TightID+TightRelIso`, `128,559` Z):**
  - `incl`: `N_Z=128559`, `f0=0.7541`, `r(==2j)=4.681e-2`, `r(>=2j)=6.448e-2`; `cz20`: `87952 / 0.9178 / 1.278e-2`; `cz10`: `54607 / 0.9524 / 7.746e-3` (`423` eq2); `cz5`: `24906 / 0.9651 / 5.581e-3` (`139` eq2); `cz2`: `5699 / 0.9693 / 5.264e-3` (`30` eq2).
- **`ZeroBias` Run 2017H (`MINIAOD`, `11.84M` ev, `27` arquivos em `T2_CH_CERN`):** submetido no CRAB3 (`261229_180635`) para cobrir dijets de `20–43 GeV` abaixo do turn-on do `HLT15` (`37–43 GeV` em `LowEGJet`).

---

## Amostras Monte Carlo

- **Pythia8 (`pythia8`):** $Z \to \mu\mu$ (`MPI ON` e `MPI OFF`), $Z$-only e HardQCD em bins de $\hat{p}_T$.
- **POWHEG + Pythia8:** eventos LHE `Zj` chuveirados com Pythia8.
- **Datasets oficiais CMS Low-PU MiNNLO CP5 (`MINIAODSIM`, via `dasgoclient`):**
  - `/DYJetsToMuMu_M-50_massWgtFix_TuneCP5_13TeV-powhegMiNNLO-pythia8-photos/RunIIFall17MiniAODv2-fixECALGT_LowPU_94X_mc2017_realistic_v10For2017H_v2-v1/MINIAODSIM` (`9,992,899` ev, `84` arquivos, `161.3 GB`, `T1_US_FNAL_Tape`).
  - `/DYJetsToMuMu_M-50_H2ErratumFix_TuneCP5_13TeV-powhegMiNNLO-pythia8-photos/RunIIFall17MiniAODv2-fixECALGT_LowPU_94X_mc2017_realistic_v10For2017H_v2-v1/MINIAODSIM` (`9,976,400` ev, `65` arquivos, `163.1 GB`, `T0_CH_CERN_Tape`).
  - `/DYJetsToMuMu_H2ErratumFix_PDFExt_TuneCP5_13TeV-powhegMiNNLO-pythia8-photos/RunIILowPUSummer20UL17MiniAODv2-106X_mc2017_realistic_v9For2017H_v1-v2/MINIAODSIM` (`9,989,000` ev, `~3.52 /fb`, CRAB3 `100% COMPLETED` `59/59` `7.2 GB`, `M6_z_all` pronto `7.3 GB` em 16 arqs).
