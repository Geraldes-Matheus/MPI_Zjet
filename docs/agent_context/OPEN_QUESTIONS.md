# Questões em Aberto — `MPI_Zjet`

> Atualizado em `2026-12-29` (`update039`). Itens de nível de partícula (1–6 abaixo) foram **resolvidos** nas Campanhas 007–009; no Bloco 3, controle Data vs MC, `ZeroBias` 3-degraus e Event Mixing real foram **resolvidos**, restando o template SPS em nível de detector e o fit final `rate_B`.

## 1. Resolvido nas Campanhas 007–009 (Nível de Partícula Fechado)
1. **$\sigma_{\mathrm{jet}}$ na Eq. (5) (`HardQCD MPI=on`):** resolvido com `100` jobs `MPI=on` (`cz2 = 23.500 ± 0.329 mb`, `cz15 = 19.435 ± 0.099 mb`, platô GLS `p = 0.17–0.21`).
2. **Pré-filtro & Jackknife do Event Mixing:** resolvido (`eff = 100.00%`, `74` jobs MIX, $\kappa_S$ estável, `Event Mixing` vs `MC Truth cDPS` concorda em `0.0%–1.2%`).
3. **Guarda `DECISION-007` (`|w| > 10^7`):** implementada em todos os workers e em `sps_to_npz.py`.
4. **Pareamento `ON/OFF` por `GLOBAL_ID`:** implementado em `bootstrap.py` e `merge_sigma_eff.py` (`audit_sigeff_r152.py` confirma identidade Eq. 5 vs $r_{15/2}$ a `2.2e-16`).
5. **Geometria/Normalização/Paths:** veto do mixer alinhado (`charged R=0.5 |eta|<2.0`), `legacy/` arquivado (`batch/lists/`), saída Condor roteada para EOS pessoal (`/eos/user/m/mgeralde/mestrado/MPI/`).
6. **Tensão de Closure & Modelos (`0/A/B/C`):** resolvida na Campanha 009 com `truth_v2` (`partonSystems`, `20M`), IRLS anti-Peelle e `Cov(r_sps, p_sdps)` exata em `rate_B` (`16.69–18.56 mb` em `cz2..cz20`, fechamento `< 2%` em `cz5..cz20`).

---

## 2. Pendências Ativas (Bloco 3 — Ponte p/ Dados Reais CMS Run 2017H)

1. **Controle Data vs MC (`cz10`), `ZeroBias` 3-degraus & Mixing Real (`[DATA-01]` — RESOLVIDO):**
   - Concluídos `M6_jer` (`Summer19UL17_JRV2_MC`, ~3%), `ZeroBias` (`2/2` -> `J_zb_clean` `489M`, $w_{\text{ZB}}=4820.93\text{ pb/ev}$), confirmação de `HLT_HIMu17_v`, filtro `Tight JetID (j.Weight()>0)` e auditoria direta no `MINIAODSIM` (*vertex splitting* + `cos(2φ)`).
   - Event Mixing 3-degraus (`15.14M` doadores, `σ_sel=0.10733 mb`, `1.78M` pares, `T_eq2=0.07557 mb`) reproduziu os Dados reais em 10 bins de `cz10` (`Data/Mix ≈ 1.00`), resolvendo a tensão de `cz10` Data vs `CP5`.
2. **Template SPS em Nível de Detector (`[SIM-01]` — PRÓXIMO PASSO):**
   - Confirmado que `106X MINIAODSIM` `prunedGenParticles` retém apenas `47` pártons `status 31–39` (`pT>=20`) em `1219` eventos `cz10==2j` (`cms_veto` reduz `r(==2j)` em apenas `3.5%`).
   - **A decidir:** gerar amostra dedicada `MPI OFF` via `cmssw_simulation/` (`step0_GEN_seeded_cfg.py`) ou dobrar `truth_v2` ao detector para obter o template SPS em nível de detector e rodar o fit final `rate_B` ($\sigma_{\mathrm{eff}} \pm \text{stat} \pm \text{syst}$).
3. **Limpezas menores remanescentes:**
   - Padronizar `mllmin=50` vs `Zj_mll60_120_13TeV_prd.input`, limpar outputs embutidos de `notebooks/Untitled*.ipynb`, e rodar `tests/physics/powheg_hooks_validation/` apenas se o shower NLO antigo voltar a ser usado.
