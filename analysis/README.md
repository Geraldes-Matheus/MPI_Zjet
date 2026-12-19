# `analysis/` — Pipelines de Análise e Biblioteca Compartilhada

A camada de análise é dividida entre a biblioteca compartilhada (`common/`) e pipelines independentes por método físico. Consulte [`../docs/physics_definitions.md`](../docs/physics_definitions.md) e [`../docs/workflows.md`](../docs/workflows.md) para detalhes completos.

---

## Estrutura Atual

| Diretório | Papel |
|---|---|
| `common/` | Biblioteca pura compartilhada (`physics/`, `statistics/`, `io/`, `plotting/`) — **sem workers HTCondor** |
| `sigma_eff_prl/` | Cálculo de $\sigma_{\mathrm{eff}}$ via Eq. (5) do PRL 132, 041901 e razão $r_{15/2}$ |
| `event_mixing/` | Construção de amostra sintética MIX ($Z$-only + HardQCD) e suíte de validação (`val_*.py`) |
| `dps_template_fit/` | Template fit de $f_{\mathrm{DPS}}$ (`fit_fdps.py` com `rate_fit_joint` e `shape_fit`) e pocket formula consistente (`eq2`/`ge2`) |
| `prd_observables/` | Observáveis e comparações no estilo PRD 93, 054019 ($\Delta S$, $\Delta p_T^{\mathrm{rel}}$, $\Delta\phi_{12}$) |
| `prl_observables/` | Observáveis e figuras no estilo PRL 132, 041901 (com `prl_stats_utils.py`, $N_{\mathrm{eff}}$ e covariância `cz2`/`cz15`) |
| `data_das/` | Ponte documentada para análise de dados reais CMS via **DasAnalysisSystem (DAS)** |
| `experimental/` | Estudos exploratórios (`exploratory_studies/calc_sigma_second_scatter.py` com `--mpi on\|off`) e ML (`machine_learning/`) |

---

## Diretórios Originais em Transição

Os diretórios históricos `MC/` e `mix/` permanecem intactos até que todos os testes de regressão nos pipelines migrados sejam executados no `lxplus` (ver [`../legacy/README.md`](../legacy/README.md)). Novos desenvolvimentos e correções devem ser feitos apenas nos pipelines migrados acima.
