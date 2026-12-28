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

1. **Produção CRAB3 & Pipeline DAS (`[DATA-01]`):**
   - CRAB3 Dados (`el8`, `CMSSW_12_4_0`) em execução (`SingleMuon 44/44`, `HighEGJet 35/35`, `LowEGJet 59/59`).
   - Suíte `analysis/data_das/` implementada (Etapa 3A `patch_das_core_dps.py` + Etapa 3C `das_to_onoff_npz.py` + scripts CRAB/pipeline + `test_data_das.py`).
   - **Próximo imediato:** aplicar patch 3A no `~/DasAnalysisSystem/Core` na `lxplus` (`apply_das_core_dps_patch.sh`), monitorar conclusão do CRAB (`check_das_crab.sh`) e rodar `run_das_data_pipeline.sh`.
2. **MC FullSim (`UL2017 Low-PU`, `[SIM-01]`):**
   - MC oficial `106X UL17 LowPU` (`DYJetsToMuMu_H2ErratumFix_PDFExt`, `9.99M` ev, `psweights`, `status 30–39`) em execução no CRAB (`261228_183045`, `el9`, commit `7a9a3395`).
   - Avaliar ao concluir se `cms_veto` (`status 31–39`) no `106X` já fornece o template SPS em nível de detector ou se será necessária amostra dedicada `MPI OFF` via `cmssw_simulation/`.
3. **Limpezas menores remanescentes:**
   - Padronizar `mllmin=50` vs `Zj_mll60_120_13TeV_prd.input`, limpar outputs embutidos de `notebooks/Untitled*.ipynb`, e rodar `tests/physics/powheg_hooks_validation/` apenas se o shower NLO antigo voltar a ser usado.
