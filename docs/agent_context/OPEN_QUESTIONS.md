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

1. **Auditoria do Projeto Summer Student & DAS (`[DATA-01]`):**
   - **Confirmado (`DAS/0052/D0_mkNtuples/DPS.json` + `SS_project`):** PDs `/SingleMuon/`, `/HighEGJet/`, `/LowEGJet/`, `/ZeroBias/` (`Run2017H-09Aug2019_UL2017_LowPU-v1/MINIAOD`), Golden JSON `Cert_306896-307082_13TeV_PromptReco_Collisions17_JSON_LowPU.txt`, `L = 219.040602572 /pb`, `AK4PFchs` (`R=4`), `Summer20UL17_RunH_V5_DATA_AK4PFchs.json`, `RoccoR2017UL.txt`.
   - **Yields reais (`D9_DPSskim_Zcut`, `16` arq):** `==2j`: `incl=7944`, `cz20=1644`, `cz10=601`, `cz5=180`, `cz2=30` (`N_PV==1`: `792/176/63/12/0`) — definindo `cz20` e `cz10` como janelas principais nos dados.
   - **Próximo imediato:** atualizar `~/DasAnalysisSystem` (`Core` na branch `feature/DPS` `e52854f0`), auditar os 4 `.cc` reais em `Core/JetObservables/bin/` (`applyDPSskim`, `applyEventMixing`, `applyPVshift`, `getDPSobservable`) e implementar Event Mixing quantitativo em Dados.
2. **CMSSW FullSim (`UL2017 Low-PU`, `[SIM-01]`):**
   - MCs oficiais MiNNLO `94X` (~10M) encontrados apenas em `TAPE` (`T1_US_FNAL_Tape` e `T0_CH_CERN_Tape`); checar `summary`/`site` do `106X` `RunIILowPUSummer20UL17MiniAODv2` e `/eos/.../DAS/0060..0074` antes de decidir entre MC oficial (`mkNtuples`/recall) vs `cmssw_simulation/` (`step0_GEN_seeded_cfg.py` + `ExternalLHEProducer`).
   - Quantificar a mudança esperada ao passar de jatos carregados (`R=0.5`) para **`AK4PFchs` (`R=0.4`)** no detector (onde `ak4_full` em `truth_v2` mostrou `sDPS` ~3× maior e `diff-MPI` ~2× maior).
3. **Limpezas menores remanescentes:**
   - Padronizar `mllmin=50` vs `Zj_mll60_120_13TeV_prd.input`, limpar outputs embutidos de `notebooks/Untitled*.ipynb`, e rodar `tests/physics/powheg_hooks_validation/` apenas se o shower NLO antigo voltar a ser usado.
