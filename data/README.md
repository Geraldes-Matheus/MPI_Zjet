# `data/` — Referência de Dados e Armazenamento

Os arquivos pesados de entrada e saída (`.hepmc.gz`, `.lhe.gz`, `.root`, `.parquet`) **não são versionados no Git** e ficam armazenados no EOS (`$EOS_BASE`, configurado em `config/cern.env`).

Consulte [`../docs/datasets_eos.md`](../docs/datasets_eos.md) para a lista completa de amostras MC e o checklist de confirmação dos dados reais do CMS.

---

## Dados Reais CMS (Run 2017H Low-PU — Status: A CONFIRMAR)

Antes de executar ou documentar a análise em dados reais com o **DasAnalysisSystem (DAS)**, confirmar nos logs e ntuples efetivos do Summer Student / DAS:

- **Primary Dataset ($Z$):** `data/README.md` anterior citava `/DoubleMuon/Run2017H-17Nov2017-v2/MINIAOD`, enquanto o relatório de Summer Student (12 set 2025) cita `/SingleMuon/Run2017H-09Aug2019_UL2017_LowPU-v1/MINIAOD` (**A CONFIRMAR**).
- **Primary Datasets (Dijet / Mixing):** `/HighEGJet` e `/LowEGJet` (Run2017H Low-PU) (**A CONFIRMAR**).
- **Luminosidade integrada, triggers e Golden JSON:** relatório cita `219.04 /pb` (**A CONFIRMAR**).

---

## Amostras Monte Carlo

- **Pythia8 (`pythia8`):** $Z \to \mu\mu$ (`MPI ON` e `MPI OFF`), $Z$-only e HardQCD em bins de $\hat{p}_T$.
- **POWHEG + Pythia8:** eventos LHE `Zj` chuveirados com Pythia8.
