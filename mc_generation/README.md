# `mc_generation/` — Geração Monte Carlo e Validação

Este diretório reúne os geradores em **Pythia8**, interface **POWHEG+Pythia8**, scripts auxiliares e ferramentas de validação. Consulte [`../docs/workflows.md`](../docs/workflows.md) para configuração de ambiente e submissão HTCondor.

---

## Subdiretórios

- `pythia8/` — fontes C++ para geração Pythia8 ($Z \to \mu\mu$ ON/OFF e HardQCD em bins de $\hat{p}_T$, padrão de `100000` eventos por job nos executáveis atuais).
- `powheg/` — configurações e shower de eventos LHE POWHEG `Zj`.
  - **Atenção:** a validação isolada de `PowhegHooks` encontra-se em [`../tests/physics/powheg_hooks_validation/`](../tests/physics/powheg_hooks_validation/) e deve ser executada antes de alterar o executável principal de produção.
- `scripts/` — scripts de compilação e preparação de ambiente.
- `validation/` — scripts migrados de checagem verdade MC / LHE (`verify_truth.py`, `check_lhe_zjets.py`).

---

## Notas de Atualização

- A preparação de listas de arquivos HepMC foi unificada em [`../batch/scripts/prepare_hepmc_list.sh`](../batch/scripts/prepare_hepmc_list.sh).
- Para geração CMSSW com seed determinística e rastreável por `job_id`, utilize [`../cmssw_simulation/step0_GEN_seeded_cfg.py`](../cmssw_simulation/step0_GEN_seeded_cfg.py).
