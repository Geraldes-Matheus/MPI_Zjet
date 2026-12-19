# `legacy/` — Política de Arquivamento e Critérios de Gate (`DECISION-001`)

Este repositório adota um **único diretório raiz `legacy/`** (evitando duplicidade com `analysis/legacy/`).

---

## 1. Regra de Transição Segura

Conforme registrado em [`../DECISIONS.md`](../DECISIONS.md), **nenhum arquivo original** de `analysis/MC/`, `analysis/mix/`, `mc_generation/`, `results/figures/` ou `results/tables/` deve ser movido ou apagado até que os pipelines migrados passem pelos critérios de validação no `lxplus`.

---

## 2. Critérios de Gate no `lxplus` (Níveis 1–7)

Antes de mover qualquer script antigo para `legacy/`, confirmar no ambiente `lxplus`:

1. **Nível 1 (Sintaxe Python):** `python3 -m py_compile` sem erros em todos os pipelines migrados.
2. **Nível 2 (Sintaxe Bash):** `bash -n` sem erros em `batch/scripts/` e wrappers `.sh`.
3. **Nível 3 (Imports):** resolução limpa de `analysis.common` e `config.paths`.
4. **Nível 4 (Testes unitários):** `tests/unit/test_common_modules.py` e `tests/unit/test_etapa3_physics.py` aprovados.
5. **Nível 5 (Integração):** `tests/integration/` aprovado com amostras pequenas.
6. **Nível 6 (Validação física):** checagens `tests/physics/` (incluindo `powheg_hooks_validation/`) revisadas.
7. **Nível 7 (Regressão numérica):** saídas dos pipelines migrados comparadas com os resultados de `results/campaigns/campaign_001..005/`.

---

## 3. Candidatos a Arquivamento (Após Gate)

Consulte [`../docs/inventory.md`](../docs/inventory.md) para o mapeamento completo de origem $\to$ substituto:

- `analysis/MC/src/fit_prd/fit_fdps_v2.py` $\to$ substituído por `analysis/dps_template_fit/src/fit_fdps.py`
- `analysis/mix/src/patch_worker_njets_above.py` $\to$ patch pontual incorporado nos workers migrados
- Duplicatas exatas (`prepare_hepmc_list.sh`, `onoff_common.py` em subpastas antigas) $\to$ unificadas em `batch/scripts/` e `analysis/common/io/`
- `analysis/MC/` e `analysis/mix/` originais $\to$ arquivamento completo somente após Nível 7 (`PASS`).
