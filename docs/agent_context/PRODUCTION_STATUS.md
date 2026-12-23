# Estado de Produção e Validação — `MPI_Zjet`

> Fontes: `PROJECT_STATUS.md` (2026-12-19), `UPDATES.txt` (`update001`–`update013`, até 2026-12-21), estado de produção reportado em `22/12/2026` (relatório retrospectivo), `tests/TEST_REPORT.md` e `results/campaigns/campaign_001..005/metadata.json`.  
> **Notas de defasagem nos arquivos originais (mantidos inalterados em `PLANNING ONLY`):**
> - `PROJECT_STATUS.md:3, 13` (congelado em `2026-12-19`) ainda lista o piloto 2k do MiNNLO+CP5 como `Pendente`.
> - `UPDATES.txt`, `DECISIONS.md` e `CONTEXT.txt` (atualizados até `2026-12-21`, commit `e59b660`) registram apenas até o Lote 1 (`2M` LHE $\to$ `2M ON + 2M OFF`, spike `p50`), ainda não refletindo a conclusão do Lote 2 (`19M` LHE $\to$ `19M ON + 19M OFF`, spikes `p251`, `p521`, `p894`) reportada em `22/12/2026`.
> - `tests/TEST_REPORT.md:9` ainda marca `bash -n` como `PENDING (lxplus)`, embora `UPDATES.txt:224` (`update008`) registre `bash -n` (`14/14`) aprovado no `lxplus`.

---

## 1. Campanha Ativa (CMS CP5) vs Pipelines e Artefatos Históricos Pré-CP5

| Área / Pipeline | Implementado | Reproduzido | Validado (Fís./Estat.) | Aprovado Dissertação | Observação / Pendência Crítica |
|---|---|---|---|---|---|
| `mc_generation/powheg` + `pythia8` (**Campanha Ativa: MiNNLO CP5 Opção A**) | **Sim** (`shower_minnlo_cp5_hepmc.cc` + `submit_minnlo_cp5.sub`) | **Acumulado: `21M ON + 21M OFF`** (`21M` LHE, estado reportado em `22/12/2026`: **Lote 1** `p0..p99` = `2M ON + 2M OFF`, 47 GB + **Lote 2** `p100..p1049` = `19M ON + 19M OFF` concluídos; **Lote 3** `p1050..p1999` = `19M ON + 19M OFF` **pendente** p/ meta **`40M ON + 40M OFF`**) | Preliminar (`check_onoff.py` em `p0..p4`); validação completa pendente | Não | **4 spikes `ubexcess_correct` identificados:** `p50` ($w=1.41\times 10^{17}$, Lote 1) e `p251`, `p521`, `p894` (Lote 2; valores individuais de $w$ e GB do Lote 2 não registrados no Git local). `DECISION-007` (`\|w\|>10^7`) **aprovada, mas 0% implementada nos workers**. Verificação preliminar `check_onoff.py` (`p0..p4`) distinta da validação completa de Event Mixing, template fit e $\sigma_{\mathrm{eff}}$. |
| Ingredientes auxiliares **CMS CP5** (`HardQCD` `MPI OFF` p/ MIX e `MPI ON` p/ $\sigma_{\mathrm{jet}}, \sigma_B$; `Z-only`) | **Não** (apenas códigos-fonte A14 em `gen_j_hardqcd.cc` e `gen_z.cc`) | Não | Não | Não | **Proposta pendente de aprovação:** portar `HardQCD` (`MPI OFF`/`ON`) para CP5 e decidir entre `Z-only LO CP5` (baseline recomendado pelo QA) vs `MiNNLO OFF CP5` (alternativa sistemática). |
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
