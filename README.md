# MPI_Zjet — Estudo de MPI e DPS em Eventos Z+jatos

Projeto de mestrado dedicado à validação de métodos de extração de **Multiple Parton Interactions (MPI)** e **Double Parton Scattering (DPS)** ($\sigma_{\mathrm{eff}}$ e $f_{\mathrm{DPS}}$) em eventos $Z(\to\mu^+\mu^-) + \text{jatos}$ com **Pythia8**, **POWHEG+Pythia8** e **Event Mixing**, preparando a aplicação em dados reais do CMS (Run 2017H Low-PU) via **DasAnalysisSystem (DAS)**.

---

## Estrutura Principal

- `docs/` — documentação hierárquica:
  - [`physics_definitions.md`](docs/physics_definitions.md) — seleções, Eq. (5), pocket formula e observáveis
  - [`statistical_methods.md`](docs/statistical_methods.md) — bootstrap, GLS, `rate_fit_joint`, `shape_fit`, covariância
  - [`workflows.md`](docs/workflows.md) — configuração de ambiente, `job_package.tar.gz` no HTCondor e execução
  - [`datasets_eos.md`](docs/datasets_eos.md) — amostras MC e pendências de confirmação para dados CMS/DAS
  - [`reproducibility.md`](docs/reproducibility.md) — padrão de campanhas (`results/campaigns/`) e níveis de validação
  - [`inventory.md`](docs/inventory.md) e [`audit_comparisons.md`](docs/audit_comparisons.md) — inventário de arquivos e auditoria
- `config/` — templates de configuração sem caminhos pessoais fixos (`paths.example.env`, `condor_paths.inc.example`, `paths.py`)
- `analysis/` — biblioteca comum (`common/`) e pipelines migrados (`sigma_eff_prl/`, `event_mixing/`, `dps_template_fit/`, `prd_observables/`, `prl_observables/`, `data_das/`, `experimental/`)
- `mc_generation/` & `cmssw_simulation/` — geração Pythia8/POWHEG, validação e simulação CMSSW
- `batch/` — empacotamento portável (`build_job_package.sh`), bootstrap de worker e template HTCondor
- `results/campaigns/` — resultados organizados por campanha com `metadata.json`
- `tests/` — suíte de verificação em níveis (`unit/`, `integration/`, `physics/`, `condor/`, `regression/`, `TEST_REPORT.md`)
- `legacy/` — política e critérios de arquivamento para código antigo (`DECISION-001`)

---

## Controle e Histórico

- [`PROJECT_STATUS.md`](PROJECT_STATUS.md) — estado atual de pipelines e campanhas
- [`DECISIONS.md`](DECISIONS.md) — decisões técnicas e científicas permanentes
- [`UPDATES.txt`](UPDATES.txt) — histórico incremental (`[update001]`, `[update002]`, ...)
- [`CONTEXT.txt`](CONTEXT.txt) — resumo compacto contínuo do projeto

---

## Ambiente de Software

Pythia8 (`8.309`), HepMC2 (`2.06.10`), FastJet (`3.5.1.2`), Python (`3.11.9`), `pyhepmc` (`2.16.1`), ROOT/DAS no `lxplus` + HTCondor.
Consulte [`docs/workflows.md`](docs/workflows.md) para configurar `config/cern.env` e gerar `job_package.tar.gz`.
