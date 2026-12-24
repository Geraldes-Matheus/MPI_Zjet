# Estado de Produção e Validação — `MPI_Zjet`

> Fontes: `PROJECT_STATUS.md`, `UPDATES.txt` (`update001`–`update020`, até 2026-12-23), `tests/TEST_REPORT.md` e `results/campaigns/campaign_001..006/metadata.json`.

---

## 1. Campanha Ativa (CMS CP5) vs Pipelines e Artefatos Históricos Pré-CP5

| Área / Pipeline | Implementado | Reproduzido | Validado (Fís./Estat.) | Aprovado Dissertação | Observação / Pendência Crítica |
|---|---|---|---|---|---|
| `mc_generation/powheg` + `pythia8` (**Campanha Ativa: MiNNLO CP5 Opção A**) | **Sim** (`shower_minnlo_cp5_hepmc.cc` + `submit_minnlo_cp5.sub`) | **Concluído: `40M ON + 40M OFF`** (`2000/2000` pares `p0..p1999`, `935 GiB` no EOS) | **Sim** (`2000/2000` verificados; 5 spikes `ubexcess`: `p50, p251, p521, p894, p1182`) | Não | Guarda `DECISION-007` (`\|w\|<1e7`) **implementada nos 8 workers** (`update015`); resultados registrados em `campaign_006_minnlo_cp5_40M/`. |
| Ingredientes auxiliares **CMS CP5** (`HardQCD` `MPI OFF` e `MPI ON`) | **Sim** (`gen_j_hardqcd_cp5.cc` + `submit_gen_j_hardqcd_cp5.sub`) | **`MPI OFF` 145/145** (`13M` ev, 11 bins, `86 GB`); `mpion=1` e `extra_mix=1` prontos | **`MPI OFF` validado** (`0` erros, `GZIP OK`) | Não | Rodar `mpion=1` (`sigma_jet` com `MPI=on` p/ Eq. 5) e `extra_mix=1` (+25/bin p/ jackknife do MIX). |
| `mc_generation/powheg` (NLO & MiNNLO LHE) | Sim | Parcial (LHEs no EOS) | Pendente | Não | Padronizar `mllmin=50` vs `60_120`; remover `powheg.input` obsoleto. |
| `mc_generation/pythia8` (**Pré-CP5:** LO A14/Monash, HardQCD, Z-only, SecondHard) | Sim (**códigos-fonte preservados no Git**) | **Amostras antigas removidas** de `MC_MPI/Pythia8/{prd,truth,mixing}/` no EOS (resultados/campanhas preservados no inventário) | Parcial (`verify_truth.py` não-ponderado) | Não | Códigos em **ATLAS A14** (`Tune:pp=21`) e **Monash** (`gen_zjets_prl.cc`). `gen_z.cc` sem `.xsec.json`; `gen_zj_secondhard.cc` duplica `"seed"`; `.sh`/`.sub` legados quebrados (`mini_bias`, `sps`, `$(SEED)`). |
| `mc_generation/pythia8` (POWHEG shower NLO antigo A14) | Sim | Parcial | Em revisão | Não | Falta `PowhegHooks.h`; rodar `tests/physics/powheg_hooks_validation/` antes de qualquer uso. |
| `cmssw_simulation` (UL2017 Low-PU) | Sim | Parcial (4 testes) | Pendente | Não | Integrar `step0_GEN_seeded_cfg.py` em `run_sim.sh` após teste. |
| `analysis/sigma_eff_prl/` | Sim (migrado) | Histórico pré-CP5 em `analysis/MC/`; `check_onoff.py` preliminar em `p0..p4` CP5 | Níveis 1–5 PASS (sintético); 6–9 e validação CP5 completa pendentes | Não | Falta guarda `DECISION-007`, estudo da estrutura pareada `ON/OFF` por `GLOBAL_ID`, desacoplar `.sub` de `analysis/MC/` e confirmar `meta_*` de `campaign_001`. |
| `analysis/event_mixing/` | Sim (migrado) | Histórico pré-CP5 em `analysis/mix/` | Parcial pré-CP5 (`71 PASS, 8 WARN, 0 FAIL`); CP5 pendente | Não | Falta guarda `DECISION-007`, parametrizar `R=0.4` full hardcoded em `val_*.py`, tratar `w <= 0` se usar `MiNNLO OFF`, e remover paths legados `analysis/mix/job/` nos `.sub`. |
| `analysis/dps_template_fit/` | Sim (migrado) | Histórico pré-CP5 em `analysis/MC/src/fit_prd/` | Níveis 1–5 PASS (sintético); 6–9 e validação CP5 completa pendentes | Não | Falta guarda `DECISION-007`, estudo da estrutura pareada `ON/OFF` por `GLOBAL_ID`, desacoplar `.sub` de `analysis/mix/job/` e testar hipóteses sobre tensão de closure em `cz20`/`cz10`/`cz5`. |
| `analysis/prd_observables/` | Sim (migrado) | Histórico pré-CP5 em `analysis/MC/src/prd/` | Parcial | Não | Falta guarda `DECISION-007`, desacoplar `.sub` de `analysis/MC/jobs/` e alinhar `delta_s` no standalone. |
| `analysis/prl_observables/` | Sim (migrado + corrigido) | Parcial | Níveis 1–5 PASS; 6–9 pendentes | Não | Falta guarda `DECISION-007`, corrigir `ana_zjets_PRL_merge_mix.py` (`sum(w_par)` $\to$ `z_weight_sum`), revisar variância com pesos negativos na Fig. 2 e desacoplar `.sub` de `analysis/MC/jobs/`. |
| `analysis/data_das/` (CMS Run2017H) | **Não** (só doc) | Não | Não | Não | Confirmar PD, triggers, Golden JSON, luminosidade e overlap antes de migrar código DAS. |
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

## 3. Verificação em 9 Níveis (`tests/TEST_REPORT.md`)

- **Níveis 1–5:** **PASS** local/sintético (`py_compile` 74/74, imports, `tests/unit/` 12/12, `run_synthetic_e2e.py` 6/6 suítes). No `lxplus`, `bash -n` (14/14) e `tests/unit/` (12/12) passaram (`update008`).
- **Níveis 6–9:** **PENDING (`lxplus`)** — validação física (`powheg_hooks_validation`), regressão numérica vs `analysis/MC/` e `analysis/mix/`, teste piloto HTCondor de `job_package.tar.gz`, e fechamento dos metadados `"A CONFIRMAR"` das campanhas.
