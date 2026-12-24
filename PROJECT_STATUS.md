# PROJECT_STATUS.md — Estado Atual dos Pipelines e Resultados

Última atualização: 2026-12-24  
Legenda de status: `Sim` | `Parcial` | `Não` | `Pendente` | `Em revisão` | `A confirmar`

> **Princípio científico:** Um código que compila ou reproduz números no disco **não** é considerado validado nem aprovado para a dissertação sem auditoria das definições físicas, fechamento estatístico e revisão de sistemáticas.

## 1. Estado dos Pipelines de Produção e Análise

| Pipeline / Área | Implementado | Reproduzido | Validado (Física/Estat.) | Aprovado p/ Dissertação | Pendências Críticas |
|---|---|---|---|---|---|
| `mc_generation/powheg` (NLO & MiNNLO LHE) | Sim | Parcial (LHEs no EOS) | Pendente | Não | Padronizar cards (`mllmin=50` vs nome `60_120`); remover `powheg.input` obsoleto. |
| `mc_generation/powheg` + `pythia8` (MiNNLO CP5 Opção A) | Sim (`shower_minnlo_cp5_hepmc.cc` + Condor) | Sim (40M ON + 40M OFF no EOS: Lotes 1, 2 e 3 concluídos com sucesso — p0..p1999) | Sim (2000/2000 pares verificados no EOS; 5 spikes `ubexcess`) | Não | Guarda `|w| < 1e7` (`DECISION-007`) validada; resultados Eq. 5, $r_{15/2}$, PRD e PRL extraídos (`campaign_006_minnlo_cp5_40M`). |
| `mc_generation/pythia8` (HardQCD CMS CP5) | Sim (`gen_j_hardqcd_cp5.cc` + Condor) | Sim (`MPI=off` 374 arq + `MPI=on` 100 arq / 8.5M ev no EOS) | Sim (`0` erros, `GZIP OK`; `MPI=on` resolveu platô Eq. 5) | Não | Concluído para Eq. 5 (`MPI=on`) e Event Mixing (`MPI=off`, 34 jobs MIX); `mpioff_lowpthat/` separado p/ bins `2-5` e `5-10`. |
| `mc_generation/pythia8` (LO PRD/PRL/HardQCD/Z/SecondHard) | Sim | Sim (amostras no EOS) | Parcial (`verify_truth.py`) | Não | Unificar geradores ativos vs legados; corrigir `.sh`/`.sub` quebrados (`mini_bias`, `sps`, `$(SEED)`). |
| `mc_generation/pythia8` (POWHEG shower) | Sim | Parcial | **Em revisão** (`PowhegHooks` harness pronto) | Não | Rodar `tests/physics/powheg_hooks_validation/run_hooks_comparison.sh` antes de alterar `shower_zjets_prd_sts1_zip.cc`. |
| `cmssw_simulation` (Run2 UL2017 Low-PU) | Sim | Parcial (4 testes) | Pendente | Não | `step0_GEN_seeded_cfg.py` criado com seed determinística e metadado JSON; integrar em `run_sim.sh` após teste. |
| `prd_observables` (`analysis/prd_observables/`) | Sim (migrado) | Sim (2000/2000 ON/OFF MiNNLO CP5) | Sim (guarda `|w|<1e7` + merges em `campaign_006`) | Não | Alinhar `mag>1.0` vs `>0.0` em `delta_s` e divisão por largura de bin no standalone. |
| `prl_observables` (`analysis/prl_observables/`) | Sim (migrado + corrigido) | Sim (2000/2000 ON/OFF MiNNLO CP5) | Sim (`fig4` e cumulativa corrigidas; `campaign_006`) | Não | Figs. 6–7 (`1HS/2HS/3HS`) vazias em HepMC comprimido `status==1` (esperado). |
| `sigma_eff_prl` (Eq. 5 + `r_15/2`) | Sim (migrado p/ `analysis/sigma_eff_prl/`) | Sim (40M MiNNLO CP5 + 100 HardQCD CP5 `MPI=on`) | **Sim** (`cz2 = 23.54±0.33 mb, p=0.17`; `cz15 = 19.44±0.11 mb, p=0.207`; `r15/2` OK) | Não | Bootstrap pareado por `GLOBAL_ID`, sub-janelas `pT_Z` e `audit_sigeff_r152.py` implementados (`update022`); rodar re-merge/auditoria no `lxplus` + sistemáticas. |
| `event_mixing` (`mix_events_worker.py` + `val_*`) | Sim (migrado p/ `analysis/event_mixing/`) | Sim (34 jobs MIX pré-filtrados `12/2`, `K=10`) | **Sim** (`72 PASS, 7 WARN, 0 FAIL, 16 INFO`; pré-filtro `eff=100.00%`) | Não | Veto do lado Z alinhado ao fit (`charged R=0.5 |eta|<2.0`, `update022`) + `--muon-jet-dr`; expandir MIX para 65–80 jobs no Bloco 2. |
| `dps_template_fit` (`fit_prd` v2/v3) | Sim (migrado p/ `analysis/dps_template_fit/`) | Sim (2000 ON / 2000 OFF / 34 MIX) | **Sim** (`cz2 eq2: 14.84 (-0.75/+0.82) mb, f_DPS=71.1%, p=0.333`) | Não | `closure_test.py` e `FIDUCIAL_PRESET=common_prl` implementados (`update022`); rodar closure na `lxplus`, Bloco 2 (sDPS ~1–2M) e ponte FullSim/Dados 2017H. |
| `data_das` (CMS Run2017H via DAS) | Não (só relatório 2025) | Não | Não | Não | Migrar scripts DAS do Summer Student; **A CONFIRMAR:** PD (`/SingleMuon/` vs `/DoubleMuon/`), triggers, Golden JSON, runs. |
| `experimental/ml_features` (`parquet_gen`, notebooks, `features`) | Parcial | Parcial | Não | Não | Corrigir `rho` em `ana_zjets_features_worker.py`, não descartar ntuple no `.sh`, limpar notebooks `Untitled*.ipynb`. |

## 2. Estado dos Conjuntos de Resultados Existentes

| Conjunto de Resultados | Localização Atual | Status | Observações |
|---|---|---|---|
| $\sigma_{\rm eff}$ Eq. (5) `cz2`/`cz15` + $r_{15/2}$ | `results/campaigns/campaign_001/` (orig. `results/figures/plots_sigma_eff/`) | Produzido / Em revisão | `cz2=34.92±0.62 mb`, `cz15=30.92±0.19 mb`, `r15/2=1.126±0.020`. Metadados exatos da campanha (ex.: `--area-sub`) a confirmar nos `.npz` do EOS/AFS. |
| $\sigma_{\rm eff}$ Eq. (5) `cz2`/`cz10` | `results/campaigns/campaign_002/` (orig. `analysis/mix/plots/sigma_eff_eq5_prl/`) | Produzido / Em revisão | `cz2=32.75±0.41 mb`, `cz10=29.58±0.14 mb`. Gerado pelo pipeline `analysis/mix` v2 (`R=0.5` provável); a confirmar. |
| Template fit `fit_v3` (`ge2` e `eq2`) | `results/campaigns/campaign_003/` (orig. `results/figures/sigma_eff_prd/`) | Produzido / Em revisão | `cz2` com p-valor razoável; `cz20/cz10/cz5` com $\chi^2/\text{ndof} \gg 1$ no `rate_fit` e `shape_fit`. |
| Validação do Event Mixing | `results/campaigns/campaign_004/` (orig. `analysis/mix/plots/validation/plots/`) | Produzido (`71 PASS, 8 WARN, 0 FAIL`) | `VAL_summary.{txt,json}` completo para `K=3`, `N=1`, `ptz<45`. |
| `fit_mpi_dps_summary.txt` + Tabelas PRD | `results/campaigns/campaign_005/` (orig. `analysis/mix/plots/fit_mpi_dps/` e `results/tables/`) | Produzido / Em revisão | Boa descrição em `ds_cz10` e `cz2`; tensão em `dptrel_cz10`/`dphijj_cz10`/`ptj1_cz10`. `tables/statistics_summary.txt` (~7.8M ON unweighted) vs `tables/98.txt` (~2.2e10 sum_w weighted POWHEG). |
| Campanha baseline MiNNLO + CMS CP5 (40M) | `results/campaigns/campaign_006_minnlo_cp5_40M/` | Produzido (superada pela 007) | Eq. 5 com `HardQCD MPI=off` (`16.68±0.24 mb`), `r15/2=1.210±0.017`, `10` MIX (`14.47±0.91 mb`). |
| **Campanha principal validada MiNNLO + CMS CP5 (40M)** | `results/campaigns/campaign_007_minnlo_cp5_40M_validated/` (plots no lxplus em `results/minnlo_cp5_40M/`) | **Validado (nível de partícula)** | Eq. 5 `MPI=on`: `cz2=23.54±0.33 mb (p=0.17)`, `cz15=19.44±0.11 mb (p=0.207)`; pré-filtro `eff=100.00%`; Mix `72 PASS, 0 FAIL`; Fit `34` MIX `cz2 eq2=14.84 (-0.75/+0.82) mb (p=0.333, f_DPS=71.1%)`. |
