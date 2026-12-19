# Fluxos de Trabalho e Execução (Local e HTCondor/lxplus)

Este documento descreve como configurar caminhos, empacotar código para o HTCondor e executar cada pipeline da estrutura migrada.

---

## 1. Configuração de Caminhos (Sem Hardcodes)

1. Copie os templates em `config/` para arquivos locais (ignorados pelo Git):
   - `config/paths.example.env` $\to$ `config/cern.env` (para shell/Python local e lxplus).
   - `config/condor_paths.inc.example` $\to$ `config/condor_paths.inc` (para arquivos `.sub` do HTCondor).
2. Carregue `config/cern.env` antes de executar scripts manualmente (`source config/cern.env`).
3. Em Python, utilize `config/paths.py`, que resolve `PROJECT_BASE`, `AFS_BASE`, `EOS_BASE` e `OUTPUT_BASE` via variáveis de ambiente sem depender de caminhos pessoais fixos.

---

## 2. Empacotamento e Submissão no HTCondor (`batch/`)

Para evitar falhas por módulos ausentes nos worker nodes do lxplus, os jobs **não** dependem de listar manualmente cada módulo de `analysis/common/` no `.sub`:

1. Gere o pacote portável:
   ```bash
   bash batch/scripts/build_job_package.sh
   ```
   Isso cria `job_package.tar.gz` contendo `analysis/common/`, o pipeline específico, `config/` e utilitários.
2. No `.sub` (baseado em `batch/templates/condor_base.sub.example`), inclua `config/condor_paths.inc` e transfira `job_package.tar.gz`.
3. O wrapper `batch/scripts/worker_bootstrap.sh` extrai o tarball no nó de trabalho, configura `PYTHONPATH` e executa o script alvo.

---

## 3. Fluxos por Pipeline

### 3.1 Geração Monte Carlo (`mc_generation/` e `cmssw_simulation/`)

- **Pythia8 puro (`mc_generation/pythia8/`):** geração Z+jets (ON/OFF) e HardQCD em bins de $\hat{p}_T$ (`100000` eventos por job padrão nos `.cc`), com lista de saída preparada por `batch/scripts/prepare_hepmc_list.sh`.
- **POWHEG + Pythia8 (`mc_generation/powheg/`):** leitura de LHE e shower; a validação isolada de `PowhegHooks` está em `tests/physics/powheg_hooks_validation/` (executar e validar distribuições antes de ativar na produção).
- **CMSSW (`cmssw_simulation/`):** para geração reprodutível com seed por job, utilize `step0_GEN_seeded_cfg.py` (registra `job_id` e `initial_seed` deterministicamente).

### 3.2 Eq. (5) do PRL e $r_{15/2}$ (`analysis/sigma_eff_prl/`)

1. Rodar workers `ana_sigma_eff_worker.py` (amostras Z ON/OFF) e `sigma_jet_worker.py` (amostra HardQCD) com a mesma grade definida na campanha.
2. Mesclar saídas com `merge_sigma_eff.py` (preservando metadados e blocos por job).
3. Extrair $\sigma_{\mathrm{eff}}$ com `extract_sigma_eff.py` (sem `--pt-min-grid`, lê obrigatoriamente dos metadados do `.npz`; se informado manualmente, valida consistência).
4. Extrair $r_{15/2}$ e covariância bootstrap com `extract_r152.py` e verificar sanidade ON−OFF com `check_onoff.py`.

### 3.3 Event Mixing (`analysis/event_mixing/`)

1. Gerar listas de entrada pareadas com `make_file_list_mixing.py`.
2. Executar `mix_events_worker.py` para construir a amostra sintética MIX.
3. Rodar a suíte de validação `val_*.py` para produzir `VAL_summary.{txt,json}`.

### 3.4 Template Fit e Pocket Formula (`analysis/dps_template_fit/`)

1. Histogramar ON, OFF e MIX com `ana_onoffmix_worker_v2.py` e mesclar com `ana_onoffmix_merge_v2.py`.
2. Ajustar $f_{\mathrm{DPS}}$ (`rate_fit_joint` e `shape_fit`) com `fit_fdps.py`.
3. Extrair $\sigma_B$ com `extract_sigma_2j.py` e $\sigma_{\mathrm{eff}}$ com `extract_sigma_eff.py` **respeitando a mesma multiplicidade (`ge2` ou `eq2`)** em $R$, $\sigma_B$ e $f_{\mathrm{DPS}}$.

### 3.5 Observáveis PRD / PRL e Estudos Experimentais

- `analysis/prd_observables/` e `analysis/prl_observables/`: produzem observáveis específicos das publicações e suas figuras (com `prl_stats_utils.py` e `N_eff`).
- `analysis/experimental/`: contém `machine_learning/` (features e modelos) e `exploratory_studies/` (ex.: `calc_sigma_second_scatter.py`, que exige explicitamente `--mpi on|off`).

---

## 4. Verificação e Testes (`tests/`)

A validação é dividida em níveis independentes registrados em `tests/TEST_REPORT.md`:
1. Sintaxe Python (`py_compile`) e Bash (`bash -n`).
2. Imports internos (`analysis.common`).
3. Testes unitários (`tests/unit/test_common_modules.py`, `test_etapa3_physics.py`).
4. Testes de integração (`tests/integration/`).
5. Validação física (`tests/physics/`), testes Condor (`tests/condor/`) e regressão numérica (`tests/regression/`).
