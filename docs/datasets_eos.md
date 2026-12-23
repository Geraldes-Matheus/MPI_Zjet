# Datasets, Amostras MC e Armazenamento em EOS

Este documento cataloga as amostras Monte Carlo do projeto e registra os pontos pendentes de confirmação para os dados reais do CMS (Run 2017H Low-PU).

---

## 1. Convenções de Armazenamento

- Todos os caminhos pessoais de AFS e EOS são configurados via `config/cern.env` (`$AFS_BASE`, `$EOS_BASE`) e `config/condor_paths.inc`, nunca diretamente no código.
- Formatos pesados gerados (`.hepmc.gz`, `.lhe.gz`, `.parquet`, `.root`) são armazenados em `$EOS_BASE` e ignorados pelo Git.
- Metadados de geração e mistura (`*.xsec.json`, `*.mix.json`, JSONs de resultados) são preservados no repositório.

---

## 2. Amostras Monte Carlo (Pythia8 e POWHEG)

| Amostra | Gerador / Processo | MPI | Uso Principal | Observações |
|---|---|---|---|---|
| `Z -> mumu` ON | Pythia8 `WeakSingleBoson:ffbar2gmZ` | ON | Sinal inclusivo / Eq. 5 / Template ON | Sem matriz de elementos $Z+2j$ |
| `Z -> mumu` OFF | Pythia8 `WeakSingleBoson:ffbar2gmZ` | OFF | Baseline SPS / Eq. 5 / Template OFF | Sem matriz de elementos $Z+2j$ |
| `Z -> mumu` ($Z$-only) | Pythia8 (veto de jatos) | OFF / controlado | Parceiro $Z$ no Event Mixing | Combinado com HardQCD |
| HardQCD ($\hat{p}_T$ bins) | Pythia8 HardQCD | Conforme campanha | $\sigma_{\mathrm{jet}}$, $\sigma_B$ e parceiro dijet do MIX | Ponderado por seção de choque em bins de $\hat{p}_T$ |
| POWHEG `Zj` + Pythia8 | POWHEG LHE + Pythia8 | ON / OFF | Comparação com ME de 1 jato real | Possui pesos positivos e negativos; verificar `PowhegHooks` em `tests/physics/powheg_hooks_validation/` |
| POWHEG MiNNLO `Zj` + Pythia8 (CMS CP5) | POWHEG MiNNLO `Zj` (`bornktmin=0.26`, `m_ll` in `[50,130]`) + Pythia8 CP5 (`PowhegHooks nFinal=-1`, `MPIveto=0`) | ON / OFF (mesmo LHE) | Campanha principal (Eq. 5, `r_15/2`, PRD/PRL, `Z-only` p/ Event Mixing) | **40M ON + 40M OFF concluídos com sucesso** (Lotes 1, 2 e 3: `p0..p1999` em `$EOS_BASE/Data/MC_POWHEG/Zjets/minnlo/hepmc/{on,off}/`). Aplicar guarda `|w| < 1e7` para spikes raros de `ubexcess` (`DECISION-007`). |

---

## 3. Dados Reais CMS (Run 2017H Low-PU — Ponte com DAS)

No relatório de Summer Student (CERN, 12 set 2025) e em `data/README.md` existem referências divergentes que precisam ser confirmadas antes da etapa em dados reais com o **DasAnalysisSystem (DAS)**:

| Item | Referência em `data/README.md` | Referência no Relatório Summer Student (2025) | Status |
|---|---|---|---|
| Primary Dataset ($Z$) | `/DoubleMuon/Run2017H-17Nov2017-v2/MINIAOD` | `/SingleMuon/Run2017H-09Aug2019_UL2017_LowPU-v1/MINIAOD` | **A CONFIRMAR** |
| Primary Datasets (Dijet / Mix) | Não listado | `/HighEGJet` e `/LowEGJet` (Run2017H Low-PU) | **A CONFIRMAR** |
| Luminosidade integrada | Não listada | `219.04 /pb` | **A CONFIRMAR** |
| Triggers / Golden JSON / Remoção de duplicados | Não especificado | A documentar a partir dos scripts DAS | **A CONFIRMAR** |

> [!WARNING]
> Não substitua nem assuma automaticamente um Primary Dataset sem verificar nos ntuples/logs da análise DAS qual PD, era UL vs 17Nov2017, triggers e JSON de certificação foram efetivamente processados.
