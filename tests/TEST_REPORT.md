# TEST_REPORT — Relatório de Verificação em 9 Níveis

Última atualização: 2026-12-19  
Regra (`DECISION-006`): testes de software (sintaxe/imports) são mantidos estritamente separados de validação física, regressão numérica e execução em lote (HTCondor).

| Nível | Categoria | Status Atual | Escopo / Observação |
|---|---|---|---|
| 1 | Sintaxe Python (`py_compile`) | **PASS** | `OK=74, FAIL=0` (Python 3.12.13 via `uv` offline nos módulos migrados, `config/`, `mc_generation/validation/`, `cmssw_simulation/` e `tests/`). |
| 2 | Auditoria `.sh` / `.sub` (`bash -n`) | **PARTIAL / PASS (estático)** | Auditoria estática Python aprovada para `10 .sub` e `14 .sh` (shebang, `if/fi`, módulos `-m`, executáveis, `transfer_input_files` e 0 hardcodes). `bash -n` nativo Linux permanece **PENDING (lxplus)** (Git Bash bloqueado no sandbox Windows). |
| 3 | Imports internos | **PASS** | Importação validada de `config.paths`, `analysis.common.*`, `sigma_eff_prl`, `dps_template_fit`, `event_mixing`, `prd_observables`, `prl_observables` e `check_lhe_zjets.py`. |
| 4 | Testes unitários (`tests/unit/`) | **PASS** | `12/12` testes aprovados (`test_common_modules.py` + `test_etapa3_physics.py`) com `numpy 2.5.5`, `scipy 1.18.1`, `matplotlib 3.11.2`. |
| 5 | Testes com dados sintéticos ("fakes") | **PASS (6/6 suítes)** | `tests/integration/run_synthetic_e2e.py`: recuperou $\sigma_{\mathrm{eff}}=29.78\text{ mb}$ (esp. `30.0`), $r_{15/2}=1.000$ (esp. `1.0`), $f_{\mathrm{DPS}}=0.799$ (esp. `0.80`) / $\sigma_{\mathrm{eff}}=30.20\text{ mb}$, `val_merge`, `prd`/`prl` merges e `check_lhe_zjets.py`; testes negativos (`--pt-min-grid` divergente e `eq2` vs `ge2`) aprovados. Workers `pyhepmc`/`fastjet` permanecem **PENDING (lxplus)**. |
| 6 | Validação física | **PENDING (lxplus)** | Executar `tests/physics/powheg_hooks_validation/run_hooks_comparison.sh` com LHE real no `lxplus`. |
| 7 | Comparação numérica (regressão) | **PENDING (lxplus)** | Comparar saída dos pipelines migrados vs `analysis/MC/` e `analysis/mix/` nos mesmos `.npz` reais. |
| 8 | Teste HTCondor | **PENDING (lxplus)** | Gerar `job_package.tar.gz` com `build_job_package.sh` e submeter job piloto no `lxplus`. |
| 9 | Reprodutibilidade de campanha | **PENDING (lxplus)** | Completar campos `"A CONFIRMAR"` e `git_commit` em `results/campaigns/campaign_001..005/metadata.json`. |

## Comandos para Execução

```bash
# Local (Windows/Linux com uv offline) ou lxplus
python3 tests/integration/run_synthetic_e2e.py
python3 -m unittest discover -s tests/unit -v

# Níveis pendentes no lxplus (com pyhepmc, fastjet, bash Linux e HTCondor)
bash -n batch/scripts/*.sh analysis/*/scripts/*.sh analysis/experimental/machine_learning/features/run_features.sh
python3 tests/integration/test_validation.py
python3 tests/integration/test_overlap.py
bash tests/physics/powheg_hooks_validation/run_hooks_comparison.sh /caminho/para/sample.lhe 20000 12345
bash batch/scripts/build_job_package.sh --include-local-env
```
