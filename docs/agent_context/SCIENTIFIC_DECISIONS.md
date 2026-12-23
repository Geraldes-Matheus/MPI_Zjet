# Decisões Científicas e Arquiteturais — `MPI_Zjet`

> Fontes: `DECISIONS.md`, `docs/physics_definitions.md`, `docs/statistical_methods.md`, `docs/physics_audit_etapa3.md`, auditoria inicial e teste colaborativo dos agentes.  
> **Regra de governança:** este documento separa estritamente **(1) Decisões Confirmadas**, **(2) Propostas Técnicas Não Aprovadas** e **(3) Inconsistências / Problemas Técnicos Verificados**.

---

## 1. Decisões Confirmadas pelo Autor (`DECISION-001` a `DECISION-007`)

| ID | Data | Decisão | Estado de Implementação |
|---|---|---|---|
| **`DECISION-001`** | 2026-12-18 | Classificar todo o código em 4 categorias (`principal`, `validacao`, `experimental`, `legado`) e centralizar arquivos substituídos em uma única pasta `legacy/` na raiz (sem `analysis/legacy/`), somente após aprovação nos níveis 1–7 no `lxplus`. | **Implementado como política** (`docs/inventory.md`, `legacy/README.md`); arquivamento **bloqueado** pelo gate Nível 7 e pelos 7 `.sub` migrados que ainda referenciam `analysis/{MC,mix}/`. |
| **`DECISION-002`** | 2026-12-18 | `analysis/common/` é estritamente biblioteca pura (sem workers HTCondor). Jobs Condor empacotam `analysis/` + `config/` em `job_package.tar.gz` via `batch/scripts/build_job_package.sh` e executam via `worker_bootstrap.sh`. | **Implementado** (`analysis/common/`, `batch/`, `tests/integration/run_synthetic_e2e.py`). |
| **`DECISION-003`** | 2026-12-18 | Separação explícita de seleções (PRD 2016 vs PRL 2024 vs CMS DAS). Na *pocket formula* $\sigma_{\mathrm{eff}} = (R/f_{\mathrm{DPS}})\,\sigma_B$, $R$, $\sigma_B$ e $f_{\mathrm{DPS}}$ devem usar **exatamente a mesma definição de multiplicidade** (`eq2` ou `ge2`), com propagação matricial $\mathrm{Var}(\sigma_{\mathrm{eff}}) = \nabla g^T C \nabla g$. | **Implementado** nos pipelines migrados (`analysis/dps_template_fit/src/extract_sigma_eff.py`, `analysis/common/statistics/uncertainties.py`). |
| **`DECISION-004`** | 2026-12-18 | Caminhos pessoais e do CERN fora do Git (`config/cern.env`, `config/condor_paths.inc` no `.gitignore`); versionar apenas `*.example` e `config/paths.py`. | **Implementado** e auditado (`run_synthetic_e2e.py` confirma 0 hardcodes nos scripts migrados). |
| **`DECISION-005`** | 2026-12-18 | `.gitignore` seletivo: ignorar `.hepmc.gz`, `.lhe.gz`, `.parquet`, `.root`, `job_package.tar.gz`, mas **preservar** `*.xsec.json`, `*.mix.json`, JSONs de resultados e `step2_DIGI_RAW_cfg.py`. | **Implementado** (`.gitignore`; nota: `gen_z.cc` ainda não emite `.xsec.json`). |
| **`DECISION-006`** | 2026-12-18 | Organizar resultados em `results/campaigns/campaign_XXX/` com `metadata.json` estrito (usar `null` / `"A CONFIRMAR"` para campos não verificados) e separar testes em 9 níveis (`tests/TEST_REPORT.md`). | **Implementado** (`campaign_001..005`, `tests/TEST_REPORT.md`); preenchimento de campos `"A CONFIRMAR"` **pendente** no `lxplus`. |
| **`DECISION-007`** | 2026-12-21 | Manter geração `Zj-MiNNLO` uniforme entre lotes e aplicar na etapa de análise guarda explícita contra *spikes* extremos de `ubexcess_correct` (ex.: $|w| > 10^7$), contabilizando eventos filtrados como diagnóstico/sistemática. | **Aprovada, mas 0% implementada nos workers** (`mix_events_worker.py`, `val_common.py`, `ana_onoffmix_worker_v2.py`, `ana_sigma_eff_worker.py`, `ana_zjets_PRL_worker.py`, `ana_zjets_MPIobs_prd_worker.py`). Quatro *spikes* já identificados nos Lotes 1–2: **`p50`, `p251`, `p521` e `p894`** (afetando pares `mpion` e `mpioff` pelo LHE compartilhado). |

---

## 2. Propostas Técnicas em Avaliação (NÃO Aprovadas pelo Usuário)

1. **Ingrediente `Z-only` do Event Mixing para a campanha CP5:**
   - *Alternativa A (baseline operacional recomendado pelo `qa-physics-auditor`, **pendente de aprovação**):* `Z-only LO CP5` (`gen_z.cc` migrado para CMS CP5 + emissão de `.xsec.json`), com pesos estritamente positivos ($w_Z = 1$) e compatibilidade imediata com `val_mixcheck_worker.py`.
   - *Alternativa B (estudo sistemático alternativo, **pendente de aprovação**):* `Zj MiNNLO OFF CP5` com veto de jatos como `--z-file`, preservando o espectro resumido de $p_T^Z$ e o recuo sub-limiar NLO, mas exigindo adaptar `val_mixcheck_worker.py`/`val_merge.py` para pesos negativos e expandir `.mix.json` (`z_weight_sum2`, `n_eff_z`).
2. **Produção `HardQCD` em CMS CP5 (`gen_j_hardqcd.cc`, **proposta pendente de aprovação**):**
   - **`MPI OFF`** em bins de $\hat{p}_T$: pool de parceiros dijet independentes para construir o template `MIX` ($\sigma_{\mathrm{sel}} = \sum w_J$).
   - **`MPI ON`** em bins de $\hat{p}_T$: amostra inclusiva de referência para estudos de seção de choque ($\sigma_{\mathrm{jet}}(>p_{T,\min}^j)$ na Eq. 5 do PRL e $\sigma_B = \sigma_{2j}$ `ge2`/`eq2` na *pocket formula*).
3. **Estudo da estrutura estatística pareada `ON/OFF` por `GLOBAL_ID` (**estudo pendente, sem implementação**):**
   - Na Opção A (`run_minnlo_pythia_cp5.sh`), `ON` e `OFF` compartilham o mesmo arquivo LHE por `GLOBAL_ID`, configurando uma **estrutura estatística pareada**. A covariância entre `ON` e `OFF` **precisa ser quantificada** por observável (sem assumir sinal positivo garantido para todos os observáveis), e deve ser **estudado** o uso de bootstrap/jackknife pareado por `GLOBAL_ID` (hoje `bootstrap.py`, `fit_fdps.py` e `extract_sigma_eff.py` tratam `ON` e `OFF` como independentes).

---

## 3. Definições Físicas e Estatísticas Implementadas no Código

- **Seleção PRL 132 (`sigma_eff_prl` vs `prl_observables`):** múons $p_T > 27\text{ GeV}$, $|\eta|<2.5$, $66 < m_{\mu\mu} < 116\text{ GeV}$; janelas `cz2` ($p_T^Z<2$) e `cz15` ($p_T^Z<15$). **Atenção à distinção real no código:** `sigma_eff_prl` usa jatos **charged-only** anti-$k_T$ $R=0.4$ (tracks $p_T>0.5$, $|\eta|<2.4$, `AREA_SUB=0` por padrão), enquanto `ana_zjets_PRL_worker.py` (`prl_observables`) usa **full-particle (`pj_all`) + subtração de área `rho`** na Fig. 2 ($R=0.7$) e nas Figs. 3–4 ($R=0.4$, com `fig4_ally` sem corte em $|y_j|$), usando **charged-only $R=0.4$** apenas na Fig. 5 (a tabela de `docs/physics_definitions.md:13` simplifica esse ponto).
- **Seleção PRD 93 e Assimetrias Geométricas (`prd_observables`, `dps_template_fit`, `event_mixing`):** múons $p_T > 20\text{ GeV}$, $|\eta|<2.5$, $60 < m_{\mu\mu} < 120\text{ GeV}$ (`len(mus)==2` em `ana_onoffmix_worker_v2.py` vs 2 líderes $\ge 2\mu$ em `val_common.py`). `prd_observables` e `dps_template_fit` usam jatos **charged-only $R=0.5$** (`|\eta|<2.0` nos constituintes do PRD vs `CONST_ETA=inf` default no `onoffmix_v2`, e `|y|<2` em `n_above` vs `|\eta|<2` em `jets`), enquanto `mix_events_worker.py` e todos os `val_*_worker.py` usam **`R=0.4` full-particle hardcoded** (e `MIX_PTZMAX=45` em `submit_mixing.sub:14`, incompatível com `--cut incl`).
- **Template Fit (`analysis/dps_template_fit/src/fit_fdps.py`):** modelo $\text{ON} = (1-f_{\mathrm{DPS}})\text{OFF} + f_{\mathrm{DPS}}\text{MIX}$; estimadores `integral`, `rate_fit_joint` (com propagação jackknife de $f_0 = N_{Z+0j}^{\mathrm{ON}}/N_Z^{\mathrm{ON}}$) e `shape_fit` (`docs/statistical_methods.md`, `docs/physics_audit_etapa3.md`).

---

## 4. Problemas Técnicos e Inconsistências Auditadas (Para Resolução Futura)

1. **Referência errada em `docs/physics_definitions.md:49` e `docs/reproducibility.md:76`:** citam `DECISION-001` para a consistência `eq2`/`ge2`, mas em `DECISIONS.md` essa regra é a **`DECISION-003`**.
2. **Tunes divergentes entre geradores:** `shower_minnlo_cp5_hepmc.cc` usa **CMS CP5** (`Tune:pp=14` + `NNPDF31_nnlo_as_0118`), enquanto `gen_j_hardqcd.cc`, `gen_z.cc`, `gen_zj_secondhard.cc` e `gen_Zj_prd_sps_zip.cc` usam **ATLAS A14** (`Tune:pp=21`), e `gen_zjets_prl.cc` usa **Monash 2013** (`Tune:pp=14`).
3. **Ausência de `PowhegHooks` no shower POWHEG antigo:** `shower_zjets_prd_sts1_zip.cc` e `powheg_shower_zjets_prd.cc` configuram `POWHEG:*` sem incluir `PowhegHooks.h` nem chamar `setUserHooksPtr(...)` (`docs/physics_audit_etapa3.md`).
4. **Card POWHEG NLO:** `mc_generation/powheg/bin/Zj_mll60_120_13TeV_prd.input` usa `mllmin 50.0` apesar do nome `60_120` (`PROJECT_STATUS.md`).
5. **Sidecars `.xsec.json`:** `gen_z.cc` não grava `.xsec.json`; `gen_zj_secondhard.cc:362-363` duplica a chave `"seed"`.
6. **Normalização e pesos negativos:**
   - `ana_zjets_PRL_merge_mix.py:132-133, 186` normaliza o `mix` por `sum(w_par)` sem ler `z_weight_sum` do `.mix.json` (violando `mix_events_worker.py:39-40`).
   - `val_mixcheck_worker.py:85` (`w <= 0`) reprova pesos negativos NLO com `FAIL` em `val_merge.py:245, 609`.
   - `mc_generation/validation/verify_truth.py` ignora pesos de evento (`ev.weights[0]`) em 100% do código.
   - `fit_fdps.py:74-77` cai em covariância multinomial inválida para somas negativas se $J < 3\,\mathrm{dim}$; `prl_stats_utils.py:35-42` pode truncar variância negativa a `0.0` no perfil da Fig. 2 com pesos NLO.
7. **Paths legados nos `.sub` migrados:** todos os **7 arquivos `.sub` de workers** em `analysis/{event_mixing,dps_template_fit,sigma_eff_prl,prd_observables,prl_observables}/condor/` ainda apontam para listas em `$(PROJECT_BASE)/analysis/{mix,MC}/...`.
