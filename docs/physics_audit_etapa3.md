# Auditoria Física e Estatística — Etapa 3

Última atualização: 2026-12-19  
Este documento registra a auditoria técnica e científica item a item antes de alterar parâmetros de produção ou resultados finais.

---

## 1. POWHEG + Pythia8 (`PowhegHooks`)
- **Arquivos auditados:**
  - `mc_generation/pythia8/src/powheg_shower_zjets_prd.cc`
  - `tests/shower_zjets_prd_sts1.cc`
  - `mc_generation/pythia8/src/shower_zjets_prd_sts1_zip.cc` (versão ativa em `run_shower_prd_zip.sh`)
- **Constatações:**
  1. Os três arquivos configuram diretivas `POWHEG:veto = 1`, `POWHEG:pTdef`, `POWHEG:nFinal`, `POWHEG:MPIveto`, etc., mas **nenhum** inclui `#include "Pythia8Plugins/PowhegHooks.h"` nem chama `pythia.setUserHooksPtr(...)`. Sem o *UserHook* conectado, o Pythia8 (v8.309 no LCG_106) ignora as diretivas `POWHEG:*`.
  2. Também faltam `SpaceShower:pTmaxMatch = 2` e `TimeShower:pTmaxMatch = 2`, necessários no matching POWHEG+Pythia8 quando o veto é feito pelo `PowhegHooks` (para que o shower comece no limite cinemático e o hook aplique o veto em `SCALUP`).
  3. Há divergência entre versões: `powheg_shower_zjets_prd.cc:92,98` usa `POWHEG:nFinal = 1` e `POWHEG:MPIveto = 1`, enquanto `shower_zjets_prd_sts1_zip.cc:122,128-129` usa `POWHEG:nFinal = 2`, `POWHEG:MPIveto = 0`, `POWHEG:vetoCount = 3`.
- **Ação segura:** Não alterar `shower_zjets_prd_sts1_zip.cc` diretamente; criado harness isolado em `tests/physics/powheg_hooks_validation/` para comparar `hooks=off` vs `hooks=on` em 1–2 arquivos LHE e cruzar com `mc_generation/validation/check_lhe_zjets.py` antes de aprovar mudança na produção.

---

## 2. `fit_fdps.py` (`rate_fit` e Covariância de $f_0$)
- **Arquivo auditado:** `analysis/dps_template_fit/src/fit_fdps.py`
- **Modelo:**
  $$r_{{\rm on}, i} - r_{{\rm sps}, i} = g\,f_0\,T_i, \qquad g = \frac{1}{\sigma_{\rm eff}}, \quad f_0 = \frac{N_{Z+0j}^{\rm ON}}{N_Z^{\rm ON}}, \quad T_i = \frac{S_i^{\rm mix}}{N_{Z0j}^{\rm mix}}.$$
- **Problema:** `rate_fit` estimava a covariância apenas de $r_{\rm on}$, tratando $f_0$ como constante exata (ignorando $\operatorname{Var}(f_0)$ e $\operatorname{Cov}(r_{{\rm on}, i}, f_0)$ na mesma amostra ON).
- **Solução matemática exata (sem termos arbitrários):**
  Calcular a covariância *jackknife* conjunta $C_{z_{\rm on}}$ de dimensão $(n_b+1)\times(n_b+1)$ para o vetor $\mathbf{z}_{\rm on} = [r_{{\rm on},1}, \dots, r_{{\rm on},n_b}, f_0]^T$. Para o resíduo $\mathbf{r}(g) = \mathbf{r}_{\rm on} - \mathbf{r}_{\rm sps} - g f_0 \mathbf{T}$, o Jacobiano exato em relação a $\mathbf{z}_{\rm on}$ é:
  $$J_{\rm on}(g) = \big[\, I_{n_b} \;\big|\; -g\,\mathbf{T} \,\big],$$
  logo:
  $$C_{\rm tot}(g) = J_{\rm on}(g)\,C_{z_{\rm on}}\,J_{\rm on}(g)^T + C_{r_{\rm sps}} + (g f_0)^2 C_T.$$
  Quando $\operatorname{Var}(f_0) = 0$ e $\operatorname{Cov}(r_{\rm on}, f_0) = 0$, $C_{\rm tot}(g)$ reduz-se identicamente à fórmula anterior (`--no-f0-cov` preservado para regressão).

---

## 3. Observáveis PRL 132, 041901 (Itens Auditados Separadamente)
- **Item A — Definição de $\rho$ por figura:**
  - Nas Figs. 2–4 do PRL, a clusterização é sobre todas as partículas (ou jatos completos / *charged-track* conforme seção), mas em `ana_zjets_features_worker.py:405,437,442` e `ana_zjets_MPIobs_prl.py:150,209` o código calculava `rho` a partir de `pj_all` (neutras + carregadas) e subtraía diretamente de jatos **apenas carregados** (`pj_tracks_r04`).
  - **Correção:** Separar `rho_all` (para R=0.7 full) e `rho_chg` (calculado sobre `pj_tracks_r04` para track-jets R=0.4) em `ana_zjets_features_worker.py`.
- **Item B — Corte de rapidez $|y_j|$ na Fig. 4:**
  - PRL Fig. 4 declara explicitamente: *"No jet rapidity cut is applied"*, enquanto `ana_zjets_PRL_worker.py:302` aplicava `abs(j.rap()) < 2.0` na Fig. 4.
  - **Correção:** Preservar `fig4_*` (retrocompatível) e adicionar `fig4_ally_*` sem corte de rapidez no worker e no merge.
- **Item C — Classificação `highpt` e normalização em `ana_zjets_PRL_worker.py`:**
  - `fig5_cls_sumw_highpt` estava aninhada dentro de `if passed_low:` (linhas 343, 389–391), aplicando o corte de baixa massa/produto sobre a região `pT2 > 15` GeV; `classify_event_prl()` (linhas 162–184) era código morto; `norm_fig3` e `norm_fig4` estavam condicionados a `and pj_all` (excluindo eventos Z com recuo vazio do denominador $N_Z$).
- **Item D — Erros estatísticos nos merges PRL (`ana_zjets_PRL_merge*.py`):**
  1. `compute_profile`: usava $\sqrt{\operatorname{var}/\sum w}$ em vez de $N_{\rm eff} = (\sum w)^2 / \sum w^2$ (`fig2_sumw2` nunca era acumulado).
  2. `compute_cumulative`: somava $w^2$ por jato em vez de $(w \cdot n_{\rm above})^2$ por evento (ignorando correlação entre múltiplos jatos do mesmo evento).
  3. $r_{15/2}$: tratava `cz2` e `cz15` como independentes apesar de `cz2` $\subset$ `cz15`, e dividia por `pure_15` sem proteger `pure_15 == 0`. Corrigido com acumulação por evento/job e bootstrap correlacionado (`bootstrap_r152`) quando $\ge 3$ jobs estão disponíveis.

---

## 4. CMSSW RNG Seeds (`step0..step4`)
- **Arquivos auditados:** `cmssw_simulation/Run2_2017_UL/MPI_Zjets_MC_UL2017/configs/step{0..4}_*.py` e `jobs/run_sim.sh`.
- **Constatações:**
  1. `step0_GEN_cfg.py:32` fixava `initialSeed = cms.untracked.uint32(12345)` para `generatorSmeared` (`VtxSmeared`).
  2. Varredura em `step1_SIM_cfg.py` e `step2_DIGI_RAW_cfg.py` mostrou que nenhum deles reconfigura `RandomNumberGeneratorService`, usando os defaults internos por step.
- **Ação segura:** Criado `step0_GEN_seeded_cfg.py` usando `VarParsing` (`jobId`, `baseSeed`), calculando `initial_seed = (base_seed + 10007 * job_id) % 900000000 + 1` e gravando JSON determinístico por job.
