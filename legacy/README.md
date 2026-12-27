# `legacy/` — Política de Arquivamento (`DECISION-001`)

Este repositório adota um **único diretório raiz `legacy/`** (evitando duplicidade com `analysis/legacy/`).

---

## 1. Status do Arquivamento (`update033`, 2026-12-27)

Todos os critérios de Gate (Níveis 1–7) foram cumpridos nas Campanhas 007–009 (`38/38 pytest` + `6/6 run_synthetic_e2e.py`). Os diretórios e scripts substituídos foram arquivados aqui via `git mv`:

| Origem arquivada | Destino em `legacy/` | Substituto ativo |
|---|---|---|
| `analysis/MC/` | `legacy/analysis_MC/` | `analysis/{prd_observables,prl_observables,sigma_eff_prl,dps_template_fit}/` |
| `analysis/mix/` | `legacy/analysis_mix/` | `analysis/event_mixing/` + `batch/lists/` |
| `analysis/test/` | `legacy/analysis_test/` | `analysis/experimental/` |
| `mc_generation/test/` | `legacy/mc_generation_test/` | `mc_generation/validation/` |
| `results/figures/`, `results/tables/` | `legacy/results_figures/`, `legacy/results_tables/` | `results/campaigns/campaign_001..009/` |
| `tests/pureDPS/`, `tests/npz/`, `tests/shower_zjets_prd_sts1.cc` | `legacy/tests_pureDPS/`, `legacy/tests_npz/`, `legacy/mc_generation/` | `mc_generation/pythia8/src/shower_minnlo_cp5_*.cc` + `tests/unit/` |
| `mc_generation/powheg/bin/powheg.input` e geradores LO/MinBias/SPS obsoletos | `legacy/mc_generation/` | `mc_generation/{powheg,pythia8}/` (`minnlo_cp5`, `hardqcd_cp5`, `sps_to_npz.py`) |
