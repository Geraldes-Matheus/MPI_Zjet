# Questões em Aberto — `MPI_Zjet`

> Atualizado em `2026-12-28` (`update034`). Itens de nível de partícula (1–6 abaixo) foram **resolvidos** nas Campanhas 007–009; o foco aberto atual é o **Bloco 3 (Dados Reais Run 2017H Low-PU + CMSSW FullSim)**.

## 1. Resolvido nas Campanhas 007–009 (Nível de Partícula Fechado)
1. **$\sigma_{\mathrm{jet}}$ na Eq. (5) (`HardQCD MPI=on`):** resolvido com `100` jobs `MPI=on` (`cz2 = 23.500 ± 0.329 mb`, `cz15 = 19.435 ± 0.099 mb`, platô GLS `p = 0.17–0.21`).
2. **Pré-filtro & Jackknife do Event Mixing:** resolvido (`eff = 100.00%`, `74` jobs MIX, $\kappa_S$ estável, `Event Mixing` vs `MC Truth cDPS` concorda em `0.0%–1.2%`).
3. **Guarda `DECISION-007` (`|w| > 10^7`):** implementada em todos os workers e em `sps_to_npz.py`.
4. **Pareamento `ON/OFF` por `GLOBAL_ID`:** implementado em `bootstrap.py` e `merge_sigma_eff.py` (`audit_sigeff_r152.py` confirma identidade Eq. 5 vs $r_{15/2}$ a `2.2e-16`).
5. **Geometria/Normalização/Paths:** veto do mixer alinhado (`charged R=0.5 |eta|<2.0`), `legacy/` arquivado (`batch/lists/`), saída Condor roteada para EOS pessoal (`/eos/user/m/mgeralde/mestrado/MPI/`).
6. **Tensão de Closure & Modelos (`0/A/B/C`):** resolvida na Campanha 009 com `truth_v2` (`partonSystems`, `20M`), IRLS anti-Peelle e `Cov(r_sps, p_sdps)` exata em `rate_B` (`16.69–18.56 mb` em `cz2..cz20`, fechamento `< 2%` em `cz5..cz20`).

---

## 2. Pendências Ativas (Bloco 3 — Ponte p/ Dados Reais CMS Run 2017H)

1. **Calibração Final Data vs MC (`cz10`) & `ZeroBias` (`[DATA-01]`):**
   - `z_data` (`D7_z_all` `128.559` Z), `dijet_data` (`J_low_clean` `34G` + `J_high_clean` `24G`) e `mc` (`M6_z_all` `7.3G`) concluídos; 12 plots Data vs MC + 5 plots dijet/ZeroBias gerados (`n=4.91`, perda `98.5%` e distorção `3x` `dptrel` `<43 GeV`).
   - `ZeroBias` Run 2017H (`261229_180635`, `2/2` running) submetido no CRAB3 para cobrir `20–43 GeV`.
   - **Próximo imediato:** rodar `applyMETfilters` (`MET/2017.info`) + `applyJERsmearing` (`Summer19UL17_JRV2_MC`) + `getPUprofile`/`applyPUprofCorrection` em `D7_z_all` + `M6_z_all` para fechar `cz10` Data vs MC; ao concluir `ZeroBias`, executar Event Mixing completo (`20–43` / `43–133` / `>=133 GeV`) e `fit_fdps` (`rate_B`).
2. **Template SPS em Nível de Detector (`[SIM-01]`):**
   - Confirmado que `106X MINIAODSIM` `prunedGenParticles` retém apenas `47` pártons `status 31–39` (`pT>=20`) em `1219` eventos `cz10==2j` (`cms_veto` reduz `r(==2j)` em apenas `3.5%`).
   - **A decidir após fechar `cz10` Data vs MC:** gerar amostra dedicada `MPI OFF` via `cmssw_simulation/` (`step0_GEN_seeded_cfg.py`) ou dobrar `truth_v2` ao detector para obter o template SPS em nível de detector.
3. **Limpezas menores remanescentes:**
   - Padronizar `mllmin=50` vs `Zj_mll60_120_13TeV_prd.input`, limpar outputs embutidos de `notebooks/Untitled*.ipynb`, e rodar `tests/physics/powheg_hooks_validation/` apenas se o shower NLO antigo voltar a ser usado.
