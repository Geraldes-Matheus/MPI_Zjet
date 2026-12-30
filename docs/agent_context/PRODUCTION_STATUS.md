# Estado de Produção e Validação — `MPI_Zjet`

> Fontes: `PROJECT_STATUS.md`, `UPDATES.txt` (`update001`–`update034`, até 2026-12-28), `tests/TEST_REPORT.md` e `results/campaigns/campaign_001..009/metadata.json`.

---

## 1. Campanha Ativa (CMS CP5) vs Pipelines e Artefatos Históricos Pré-CP5

| Área / Pipeline | Implementado | Reproduzido | Validado (Fís./Estat.) | Aprovado Dissertação | Observação / Pendência Crítica |
|---|---|---|---|---|---|
| `mc_generation/powheg` + `pythia8` (**Campanha Ativa: MiNNLO CP5 Opção A**) | **Sim** (`shower_minnlo_cp5_hepmc.cc` + `submit_minnlo_cp5.sub`) | **Concluído: `40M ON + 40M OFF`** (`2000/2000` pares `p0..p1999`, `935 GiB` no EOS) | **Sim** (`2000/2000` verificados; 5 spikes `ubexcess`: `p50, p251, p521, p894, p1182`) | Não | Guarda `DECISION-007` (`\|w\|<1e7`) **implementada nos 8 workers** (`update015`); resultados registrados em `campaign_006_minnlo_cp5_40M/`. |
| Ingredientes auxiliares **CMS CP5** (`HardQCD` `MPI OFF` e `MPI ON`) | **Sim** (`gen_j_hardqcd_cp5.cc` + `submit_gen_j_hardqcd_cp5.sub`) | **`MPI OFF` 774 arq + `MPI ON` 100 arq** (`8.5M` ev) no EOS | **Validado** (`0` erros, `GZIP OK`) | Não | Concluído (`MPI=on` p/ Eq. 5 e `MPI=off` p/ `74` jobs MIX). |
| `mc_generation/powheg` (NLO & MiNNLO LHE) | Sim | Parcial (LHEs no EOS) | Pendente | Não | Padronizar `mllmin=50` vs `60_120`; remover `powheg.input` obsoleto. |
| `mc_generation/pythia8` (**Pré-CP5:** LO A14/Monash, HardQCD, Z-only, SecondHard) | Sim (**códigos-fonte preservados no Git**) | **Amostras antigas removidas** de `MC_MPI/Pythia8/{prd,truth,mixing}/` no EOS (resultados/campanhas preservados no inventário) | Parcial (`verify_truth.py` não-ponderado) | Não | Códigos em **ATLAS A14** (`Tune:pp=21`) e **Monash** (`gen_zjets_prl.cc`). `gen_z.cc` sem `.xsec.json`; `gen_zj_secondhard.cc` duplica `"seed"`; `.sh`/`.sub` legados quebrados (`mini_bias`, `sps`, `$(SEED)`). |
| `mc_generation/pythia8` (POWHEG shower NLO antigo A14) | Sim | Parcial | Em revisão | Não | Falta `PowhegHooks.h`; rodar `tests/physics/powheg_hooks_validation/` antes de qualquer uso. |
| `cmssw_simulation` (UL2017 Low-PU) | Sim | **Sim (MC 106X 9.99M ev)** | Em revisão | Não | `M6_z_all` -> `M6_jer` (`Summer19UL17_JRV2_MC`, ~3%). Auditoria direta no `MINIAODSIM` confirma *vertex splitting* (`<trpu>=3.00`, `<nVtx|intpu=0>=3.08`) e `cos(2φ)` (`±4%`) intrínsecos ao `106X`. `prunedGenParticles` retém só `47` `status 31–39`; próximo: template SPS dedicado (`MPI OFF` ou `truth_v2` dobrado). |
| `analysis/sigma_eff_prl/` | Sim (migrado) | Campanha 008 (`40M` MiNNLO CP5 + `100` HardQCD `MPI=on`) | **Validado (nível de partícula)** (`cz2=23.500±0.329`, `cz15=19.435±0.099 mb`, `r15/2=1.209±0.017`, bootstrap pareado `2000/2000`) | Não | Concluído no nível de partícula; falta FullSim/Dados e sistemáticas experimentais. |
| `analysis/event_mixing/` | Sim (migrado) | Campanha 008 (`74` jobs MIX pré-filtrados `12/2`, `K=10`) | **Validado** ($\kappa_S$ estável `65–74`, $\mu$-jato `1.065±0.038%`, `Event Mixing` vs `cDPS truth` `0.0%–1.2%`) | Não | Pronto para Dados Reais 2017H Low-PU (`[DATA-01]`). |
| `analysis/dps_template_fit/` | Sim (migrado) | Campanha 009 (`2000 ON / 2000 OFF / 74 MIX / 1000 truth_v2 20M`) | **Validado (nível de partícula)** (`rate_B` `16.69 (-1.06/+1.21)`..`18.56 (-0.70/+0.76)` mb, `p=0.28–0.77`; Bloco 3 `<2%` `cz5..cz20`) | Não | Campanha 009 fechada (`124` plots CMS em `/eos/user/m/mgeralde/mestrado/MPI/results/campaign_009_plots_thesis/`); próximo: Bloco 3 (FullSim + 2017H). |
| `analysis/prd_observables/` | Sim (migrado) | Campanha 006/007 (`2000/2000` ON/OFF MiNNLO CP5) | **Validado** (guarda `DECISION-007` ativa) | Não | Alinhar `delta_s` no standalone. |
| `analysis/prl_observables/` | Sim (migrado + corrigido) | Campanha 006/007 (`2000/2000` ON/OFF MiNNLO CP5) | **Validado** (`fig4` e cumulativa corrigidas; `r15/2 -> 1.00`) | Não | Revisar variância com pesos negativos na Fig. 2 e rodar `powheg_hooks_validation`. |
| `analysis/data_das/` (CMS Run2017H) | **Sim** (Etapa 3A + 3C) | **5/5 CRAB3 + 3-tier Mixing OK** | **Validado (Mixing/Controle); Fit pendente** | Não | `ZeroBias` 100% (`2/2`, `J_zb_clean` `489M`) + `SingleMuon` (`HLT_HIMu17_v`) + `LowEGJet` + `HighEGJet`. `Tight JetID (j.Weight()>0)` ativo. Mixing 3-degraus (`15.14M` doadores, `σ_tot=0.10733 mb`, `1.78M` pares, `T_eq2=0.07557 mb`): `Data/Mix ≈ 1.00` em 10 bins de `cz10` (`dptrel`, `dphijj`) + plots 1D ($\phi_Z$) + PRL Fig. 2 (`ZeroBias` unbiased) & Fig. 3. |
| `analysis/experimental/` (ML + `calc_sigma_second_scatter.py`) | Parcial | Parcial | Não | Não | Limpar `notebooks/Untitled*.ipynb`. |

---

## 2. Campanhas Históricas Pré-CP5 Preservadas (`results/campaigns/`)

> **Atenção:** Todas as 5 campanhas abaixo são **campanhas históricas pré-CP5** (`status: "produced"`, nenhum `validated` ou `thesis_approved`), preservadas conforme o inventário existente (mesmo após remoção das amostras antigas em `MC_MPI/Pythia8/{prd,truth,mixing}/` no EOS). Geradores/tunes específicos só são atribuídos onde sustentados pelos metadados ou arquivos.

| Campanha | Origem | Status (`metadata.json`) | Resultados Principais Observados |
|---|---|---|---|
| `campaign_001` | `results/figures/plots_sigma_eff/` | `produced` | $\sigma_{\mathrm{eff}}$ Eq. (5): `cz2 = 34.92 ± 0.62 mb`, `cz15 = 30.92 ± 0.19 mb`; $r_{15/2} = 1.126 ± 0.020$ (`\|y\|<2`), `1.119 ± 0.019` (no rap cut). Seleção/amostra exata (`--area-sub`, `jet_r`, `muon_pt_min`) `"A CONFIRMAR"`. |
| `campaign_002` | `analysis/mix/plots/sigma_eff_eq5_prl/` | `produced` | $\sigma_{\mathrm{eff}}$ Eq. (5) v2: `cz2 = 32.75 ± 0.41 mb`, `cz10 = 29.58 ± 0.14 mb`. Parâmetros/amostra exatos `"A CONFIRMAR"`. |
| `campaign_003` | `results/figures/sigma_eff_prd/` | `produced` | `fit_v3` (`ge2` e `eq2`, pré-CP5): `cz2` com $p$-valor razoável (`0.049`/`0.077`/`0.319`), mas `cz20`/`cz10`/`cz5` com $\chi^2/\text{ndof} \gg 1$ (origem física vs instrumental permanece em aberto). |
| `campaign_004` | `analysis/mix/plots/validation/plots/` | `produced` | `VAL_summary` (pré-CP5, Pythia8 LO não-ponderado conforme `VAL_summary.txt`): `71 PASS, 8 WARN, 0 FAIL, 15 INFO` (`K=3, N=1, ptz<45`, `2.447.859` eventos; os 6 WARNs conjuntos ocorrem em `all`/`ptz45`, enquanto `ptz15` e `ptz10` tiveram `PASS`). |
| `campaign_005` | `analysis/mix/plots/fit_mpi_dps/` + `results/tables/` | `produced` | `fit_mpi_dps_summary.txt` + `statistics_summary.txt` (~7.8M ON unweighted) + `98.txt` (~2.24e10 `sum_w` POWHEG ponderado; identificação exata da amostra pendente). |

---

## 3. Verificação e Gate (`tests/TEST_REPORT.md` — `update039`)

- **Local (`Windows`):** `tests/integration/run_synthetic_e2e.py` **`PASS (6/6)`** (auditoria de `14 .sub`, `23 .sh`, `0` hardcodes); `py_compile` OK.
- **`lxplus` (`LCG_106`):** `tests/unit/test_data_das.py` (**`9/9 PASSED`**), `run_synthetic_e2e.py` **`PASS (6/6)`**.
- **`lxplus` (`LCG_109` / `Core!262`):** `5/5` CRAB3 concluídos (`ZeroBias` `2/2` -> `J_zb_clean` `489M`), `M6_jer` (`Summer19UL17_JRV2_MC`), `plot_zjets_kinematic_control.py` (5 plots 1D), `plot_dijet_trigger_control.py` (3-tier `20–500 GeV`), e `run_3tier_data_mixing.py` (`1.78M` pares, `T_eq2=0.07557 mb`, plots 10 bins + `log_dnn` + PRL 132).
