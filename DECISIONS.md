# DECISIONS.md — Registro de Decisões Técnicas e Científicas

Este documento registra decisões arquiteturais, estatísticas e físicas do projeto `MPI_Zjet` para garantir rastreabilidade ao longo do mestrado.

---

### DECISION-001 — Classificação de Código em 4 Categorias e Pasta `legacy/` Única
- **Data:** 2026-12-18
- **Tópico:** Organização do repositório e tratamento de versões antigas (`analysis/MC` vs `analysis/mix`).
- **Decisão:** Classificar todo o código em 4 categorias com base no papel científico e nas dependências (não apenas na idade):
  1. `principal`: fluxo ativo para a dissertação;
  2. `validacao`: ferramentas de verificação, fechamento e testes;
  3. `experimental`: estudos exploratórios (ML, testes de second scatter, Rivet);
  4. `legado`: implementações substituídas, movidas para uma **única pasta `legacy/` na raiz** com `legacy/README.md` explicando o motivo e o substituto.
- **Motivo:** Evitar perda de histórico/métodos alternativos (como `fit_mpi_dps.py`, útil como validação) e evitar redundância entre `legacy/` na raiz e `analysis/legacy/`.
- **Arquivos afetados:** `docs/inventory.md`, todos os diretórios de `analysis/`, `mc_generation/`, `tests/`, `results/`.

---

### DECISION-002 — `analysis/common/` Estritamente Biblioteca Pura + Empacotamento Condor
- **Data:** 2026-12-18
- **Tópico:** Separação entre código compartilhado e workers HTCondor.
- **Decisão:** `analysis/common/` conterá apenas módulos puros (`physics/`, `statistics/`, `io/`, `plotting/`), **sem** workers executáveis (`sigma_jet_worker.py` permanece em `sigma_eff_prl/src/`, `mix_events_worker.py` em `event_mixing/src/`). Para submissões HTCondor, empacotar `analysis/` + `config/` em `job_package.tar.gz` e descompactar no worker definindo `PYTHONPATH`.
- **Motivo:** Evitar dependências cruzadas difíceis de controlar e evitar falhas no Condor causadas por listas manuais incompletas em `transfer_input_files`.
- **Arquivos afetados:** `analysis/common/`, `batch/`, arquivos `.sub` e `.sh`.

---

### DECISION-003 — Separação Explícita de Definições Físicas e Consistência `eq2` vs `ge2`
- **Data:** 2026-12-18
- **Tópico:** Seleções físicas (PRD 2016 vs PRL 2024 vs CMS DAS) e consistência matemática na *pocket formula*.
- **Decisão:**
  1. Documentar e parametrizar explicitamente cada seleção (não misturar resultados de $R=0.5, p_T^\mu>20$ com $R=0.4, p_T^\mu>27$).
  2. Garantir que $R$, $\sigma_B$ e $f_{\rm DPS}$ em $\sigma_{\rm eff} = (R / f_{\rm DPS})\sigma_B$ usem **exatamente a mesma definição de multiplicidade** (`eq2` ou `ge2`), produzindo e armazenando os resultados `eq2` e `ge2` separadamente.
  3. Adotar propagação geral de incertezas por matriz de covariância $\operatorname{Var}(\sigma_{\rm eff}) = \nabla g^T C \nabla g$ para $\mathbf{x} = (\sigma_B, f_{\rm DPS}, R)^T$ (mantendo modo independente apenas quando correlações forem demonstradamente desprezíveis).
- **Motivo:** Evitar viés sistemático (~7% observado entre exclusivo e inclusivo) e subestimação de incertezas.
- **Arquivos afetados:** `analysis/MC/src/fit_prd/extract_sigma_eff.py`, `fit_fdps.py`, `docs/physics_definitions.md`, `docs/statistical_methods.md`.

---

### DECISION-004 — Caminhos Locais e Pessoais Fora do Git
- **Data:** 2026-12-18
- **Tópico:** Centralização de paths de AFS, EOS, CMSSW e LCG.
- **Decisão:** Versionar apenas `config/paths.example.env`, `config/cern.env.example`, `config/condor_paths.inc.example` e `config/paths.py` (loader independente de shell). Manter `config/cern.env` e `config/condor_paths.inc` fora do Git. Usar sintaxe nativa HTCondor (`include : ...`) em `.inc`, sem comandos bash.
- **Motivo:** Permitir execução portátil (local, lxplus, worker Condor) e colaboração sem expor caminhos pessoais no repositório.
- **Arquivos afetados:** `.gitignore`, `config/`, todos os `.sh`, `.sub` e `.py` com paths hardcoded.

---

### DECISION-005 — Política Seletiva de `.gitignore` para Artefatos Científicos
- **Data:** 2026-12-18
- **Tópico:** Arquivos grandes e metadados científicos.
- **Decisão:** Ignorar arquivos binários/grandes regeneráveis (`.hepmc.gz`, `.lhe.gz`, `.parquet`, `.root`, `job_package.tar.gz`), mas **preservar** no Git arquivos leves de metadados essenciais à reprodutibilidade (`*.xsec.json`, `*.mix.json`, JSONs de resultados científicos) e `cmssw_simulation/.../step2_DIGI_RAW_cfg.py`. Avaliar `tests/rivet/teste_{on,off}.yoda` (15 MB cada) individualmente antes de decidir.
- **Motivo:** Ignorar `.xsec.json`/`.mix.json` faria perder seções de choque e parâmetros necessários para reproduzir pesos e misturas.
- **Arquivos afetados:** `.gitignore`.

---

### DECISION-006 — Rastreabilidade por Campanha e Verificação em 9 Níveis
- **Data:** 2026-12-18
- **Tópico:** Organização de resultados e protocolo de testes.
- **Decisão:** Organizar resultados em `results/campaigns/campaign_XXX/` com `metadata.json` explícito (sem suposições para campos desconhecidos, distinguindo *preliminar*, *produzido*, *reproduzido*, *validado* e *aprovado*). Separar testes em `tests/{unit,integration,physics,condor,regression}/` com `tests/TEST_REPORT.md` nos 9 níveis (sintaxe ≠ validação física).
- **Motivo:** Garantir que todo número citado na dissertação tenha origem, seleção e status de validação auditáveis.
- **Arquivos afetados:** `results/`, `tests/`.

---

## DECISION-007 — Tratamento de *spikes* numéricos (`ubexcess_correct`) no `Zj-MiNNLO`
- **Data:** 2026-12-21
- **Status:** Aprovada
- **Contexto:** Na inspeção dos primeiros 2M eventos (Lote 1, `p0..p99`), 99 jobs tiveram $\sigma_{\mathrm{gen}} \approx 2016\text{ pb}$ (`median(|w|) = 2374.2`, `p99.9 ~ 4000`, máximo normal observado `4.24e5`), enquanto 1 único evento em `p50` apresentou *spike* numérico de `ubexcess_correct` com $w = 1.41 \times 10^{17}$ (sem afetar nenhum outro evento).
- **Decisão:** Manter a geração uniforme (sem alterar o gerador entre lotes) e aplicar na etapa de análise de eventos `Zj-MiNNLO` uma guarda explícita contra *spikes* extremos (ex.: $|w| > 10^7$, contabilizando e reportando quantos eventos foram filtrados como sistemática/diagnóstico).
- **Arquivos afetados:** pipelines de análise ao processar `MC_POWHEG/Zjets/minnlo/hepmc/`.


---

### DECISION-008 — Fechamento MC-Truth Residual 2D (`c_JES(|y|, pT)`) para Template SPS `MPI-OFF` FullSim + Validação `Model A`
- **Data:** 2026-12-30
- **Status:** Aprovada
- **Contexto:** Na comparação direta entre o MC oficial `M6_jer` (`MiNNLO+Pythia8 CP5 MPI-ON`, `<rho> = 2.75`) e a produção dedicada `SPS_sps_2j` (`MiNNLO+Pythia8 CP5 MPI-OFF` FullSim `106X`, `<rho> = 1.68`), ambos calibrados com a mesma JEC `Summer19UL17_V5_MC` (derivada em `MPI-ON`), `M6_jer` fecha em `med(pT_reco/pT_gen) = 1.005`, enquanto `SPS_sps_2j` apresenta sobre-calibração uniforme de `+5.5%` (`1.049–1.077`), inflando `r_SPS` em `+25%` (1 jato) e `+40%` (2 jatos).
- **Decisão:** Aplicar na análise `run_data_sps_fit_and_r152.py` o fator residual de fechamento MC-truth 2D $c_{\mathrm{JES}}(|y|, p_T) = R_{\mathrm{M6\_jer}}(|y|, p_T) / R_{\mathrm{SPS}}(|y|, p_T)$ (`0.945–0.956` no barrel $|y|<1.3$; `0.917–0.947` no endcap $1.3 \leq |y| < 2.0$, salvo em `sps_jes_closure.json` com opção `--no-jes-closure` para sistemática) sobre os jatos reconstruídos de `SPS_sps_2j` e `SPS_sps_1j`, e reportar o ajuste `rate_B` (`A=1` após `c_JES`) em conjunto com o ajuste 2-parâmetros `Model A` (`r_Data = A * r_SPS + g * f0 * T`) e `shape_fit`.
- **Arquivos afetados:** `analysis/data_das/src/run_data_sps_fit_and_r152.py`, `tests/unit/test_sim_sps_pilot.py`.
