# Histórico Factual do Projeto — `MPI_Zjet`

> Registro estritamente factual extraído de `UPDATES.txt`, `CONTEXT.txt`, `git log`, do estado reportado do chat anterior (`22/12/2026`) e das sessões atuais da equipe de agentes. Nenhum evento ou detalhe não documentado foi inventado.

---

## 1. Marcos Registrados no Repositório (`UPDATES.txt`, `CONTEXT.txt`, `git log`)

- **2026-12-18 (`[update001]` / Etapas 0–1):** Auditoria inicial dos 4 artigos/relatórios base e do repositório; criação de `UPDATES.txt`, `CONTEXT.txt`, `PROJECT_STATUS.md`, `DECISIONS.md` (`DECISION-001`..`006`), `config/`, `docs/inventory.md`, `docs/audit_comparisons.md` e `.gitignore` seletivo.
- **2026-12-18 (`[update002]` / Etapa 2 Parte 1):** Criação de `analysis/common/` (biblioteca pura), `batch/` (`build_job_package.sh`, `worker_bootstrap.sh`), migração de `analysis/sigma_eff_prl/` e estrutura `tests/` em 9 níveis.
- **2026-12-19 (`[update003]` / Etapa 2 Parte 2):** Promoção de `onoff_common.py` para `analysis/common/io/`; migração de `analysis/event_mixing/` e `analysis/dps_template_fit/` (consistência `eq2`/`ge2` e propagação matricial).
- **2026-12-19 (`[update004]` / Etapa 2 Parte 3):** Unificação de `prepare_hepmc_list.sh` em `batch/scripts/`; migração de `analysis/prd_observables/`, `analysis/prl_observables/`, `analysis/data_das/README.md`, `analysis/experimental/` e `mc_generation/validation/`.
- **2026-12-19 (`[update005]` / Etapa 3):** Auditoria físico-estatística em `docs/physics_audit_etapa3.md`; criação de `tests/physics/powheg_hooks_validation/`, `fit_fdps.py` com jackknife conjunto de $f_0$, correções PRL (`N_eff`, `fig4_ally`, `highpt`, `r_15/2` correlacionado), `rho_chg` em features, e `step0_GEN_seeded_cfg.py`.
- **2026-12-19 (`[update006]` / Etapa 4):** Criação de `docs/{physics_definitions,statistical_methods,workflows,datasets_eos,reproducibility}.md`, organização de `results/campaigns/campaign_001..005/` e `legacy/README.md`.
- **2026-12-19 (`[update007]`–`[update009]` / Testes Sintéticos e `lxplus`):** `run_synthetic_e2e.py` (6/6 suítes PASS), `tests/unit/` (12/12 PASS), correções de NumPy 2.x e de ordem do `PYTHONPATH` (`LCG_106` antes de `PYTHON_LIBS`) após testes no `lxplus`.
- **2026-12-19 a 2026-12-21 (`[update010]`–`[update013]` / MiNNLO + CMS CP5):**
  - Implementada Opção A (`shower_minnlo_cp5_hepmc.cc` + `compile_shower_minnlo_cp5.sh` + `run_minnlo_pythia_cp5.sh` + `submit_minnlo_cp5.sub`).
  - Piloto pós-correção (`DISABLE_RWL=1`, `request_memory = 2500 MB`) e **Lote 1** (2M eventos, `p0..p99`, 47 GB) concluídos com sucesso.
  - Detectado 1 *spike* isolado de `ubexcess_correct` em `p50` ($w = 1.41 \times 10^{17}$), originando a **`DECISION-007`** (`|w| > 10^7`).
  - `submit_minnlo_cp5.sub` atualizado com seleção CLI (`batch1=1`, `batch2=1`, `batch3=1`, `pilot=1`, `JOB_OFFSET=<id>`) — commit `e59b660`.

---

## 2. Estado Reportado do Chat Anterior (`2026-12-22`, pré-sincronização no Git)

- **Conclusão do Lote 2 MiNNLO + CMS CP5 (`batch2=1`, `p100..p1049`, `950 x 20k = 19M` LHE $\to$ `19M ON + 19M OFF`):** somado ao Lote 1 (`2M` LHE $\to$ `2M ON + 2M OFF`), o acumulado atingiu **`21M ON + 21M OFF`** (`21M` LHE) produzidos no EOS, restando **pendente o Lote 3 (`batch3=1`, `p1050..p1999`, `19M` LHE $\to$ `19M ON + 19M OFF`)** para a meta de **`40M ON + 40M OFF`** (`40M` LHE).
- **Registro acumulado de 4 *spikes* numéricos:** **`p50`** (Lote 1) e **`p251`**, **`p521`** e **`p894`** (Lote 2).
- **Verificação preliminar e limpeza no EOS:** `check_onoff.py` executado preliminarmente em **`p0..p4`** da campanha MiNNLO+CP5 (distinto da validação completa de Event Mixing, template fit e $\sigma_{\mathrm{eff}}$); amostras antigas removidas das pastas `MC_MPI/Pythia8/{prd,truth,mixing}/` no EOS (preservando códigos-fonte no Git e resultados/campanhas históricas no inventário). *(Nota: esses registros de 22/12/2026 ainda não foram gravados em `UPDATES.txt`/`DECISIONS.md`/`PROJECT_STATUS.md`, mantidos intactos em `PLANNING ONLY`).*

---

## 3. Sessões Atuais da Equipe de Agentes (`2026-12-22` / `2026-12-23`)

- **Auditoria inicial *read-only* aprovada pelo usuário:** confirmada raiz Git real em `MPI_Zjet/`, inventário de scripts/fluxos, entendimento científico (MiNNLO+CP5, A14/Monash, MPI ON/OFF, HardQCD, SecondHard, DY, truth, observáveis, $\sigma_{\mathrm{eff}}$), estado de validação e proposta de 6 agentes HEP.
- **Configuração da equipe em modo `PLANNING ONLY`:** criação de `.agents/rules/planning-only.md`, `.agents/agents/{hep-coordinator,mc-generator-engineer,event-mixing-specialist,dps-stats-analyst,condor-ops-engineer,qa-physics-auditor}.md` e `docs/agent_context/*.md`, além de verificação *read-only* da conectividade MCP do Trello (sem criação/alteração de cartões).
- **Teste colaborativo adversarial (*read-only*):** avaliação conjunta por `mc-generator-engineer`, `event-mixing-specialist` e `qa-physics-auditor` sobre MiNNLO+CP5 e Event Mixing, identificando: `DECISION-007` ainda 0% implementada nos workers; necessidade de quantificar covariância e estudar bootstrap/jackknife pareado `ON/OFF` por `GLOBAL_ID`; 7 arquivos `.sub` migrados ainda apontando para listas em `analysis/{MC,mix}/`; bug de normalização em `ana_zjets_PRL_merge_mix.py` (`sum(w_par)` vs `z_weight_sum`); armadilhas com pesos negativos (`val_mixcheck_worker.py`, `verify_truth.py`, `fit_fdps.py` $J<3\,\mathrm{dim}$, `prl_stats_utils.py`); distinção `pj_all` (Figs. 2–4) vs charged-only (Fig. 5) em `ana_zjets_PRL_worker.py`; e separação estrita entre fatos comprovados e hipóteses de closure em `cz10`, bem como entre alternativas propostas (`Z-only LO CP5` vs `MiNNLO OFF`; `HardQCD CP5`) e decisões aprovadas.
