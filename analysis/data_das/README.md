# Análise em Dados Reais CMS Run 2017H Low-PU & MC FullSim (`analysis/data_das/`)

Este módulo implementa a ponte completa entre as ntuples do **DasAnalysisSystem (DAS)** (`Core!262`) e o ajustador validado `rate_B` (`analysis/dps_template_fit/`), cobrindo:
1. Submissão e monitoramento reprodutível no **CRAB3** (Dados `Run 2017H Low-PU` + MC oficial `106X UL17 Low-PU`).
2. Patches idempotentes da **Etapa 3A** no `~/DasAnalysisSystem/Core` (`feature/DPS-v2`).
3. Pipeline pós-CRAB com correção dos **5 problemas identificados no fluxo do Summer Student 2025**.
4. Conversor `DAS ROOT -> onoff_common .npz` + Event Mixing quantitativo ($K$-fold, veto $\Delta R(\mu, j)$, normalização exata $T = \sigma_{\mathrm{sel}}(2j)\ [\mathrm{mb}]$) e gráficos de controle `CMS Work in Progress (13 TeV)`.

---

## 1. Datasets Confirmados & Produção CRAB3

- **Golden JSON:** `/afs/cern.ch/cms/CAF/CMSCOMM/COMM_DQM/certification/Collisions17/13TeV/Final/Cert_306896-307082_13TeV_PromptReco_Collisions17_JSON_LowPU.txt`
- **Luminosidade integrada:** $L = 219.040602572\text{ pb}^{-1}$
- **Jatos & Calibrações:** `AK4PFchs` ($R=0.4$), JEC `Summer20UL17_RunH_V5_DATA_AK4PFchs.json`, Rochester `RoccoR2017UL.txt`
- **Produção CRAB3 (`137.6 GB` em `$EOS_BASE/das_ntuples_2017H/` — `5/5` 100% concluídas):**
  - **Dados (`el8`, `CMSSW_12_4_0`):** `/SingleMuon/...` (`55/55`, `56 GB` -> `D7_z_all` `1.3 GB`, `128,559` Z, `HLT_HIMu17_v` = `Bit[2]`), `/LowEGJet/...` (`66/66`, `37 GB` -> `J_low_clean` `34 GB`), `/HighEGJet/...` (`40/40`, `36 GB` -> `J_high_clean` `24 GB`).
  - **ZeroBias (`el8`, `CMSSW_12_4_0`):** `/ZeroBias/Run2017H-09Aug2019_UL2017_LowPU-v1/MINIAOD` (`261229_180635`, `2/2`, `1.4 GB`, `5,506,345` ev -> `J_zb_clean` `489 MB`) para cobrir `20–43 GeV` no Event Mixing.
  - **MC FullSim (`el9`, `CMSSW_16_0_5_patch1`, commit `7a9a3395`):** `/DYJetsToMuMu_H2ErratumFix_PDFExt_TuneCP5_13TeV-powhegMiNNLO-pythia8-photos/RunIILowPUSummer20UL17MiniAODv2-106X_mc2017_realistic_v9For2017H_v1-v2/MINIAODSIM` (`59/59`, `7.2 GB`, `9,989,000` eventos, `~3.52 /fb`, `psweights` + `genParticles` status `20–39`), calibrado em `M6_z_all` -> `M6_jer` (`Summer19UL17_JRV2_MC`).
  - **SPS FullSim (`MPI-OFF`, `CMSSW_10_6_48_patch1`, `106X_mc2017_realistic_v9For2017H_v1`):** `499/500 sps_2j` (`19.96M` equiv. / `225,483` ev, `58,937` RECO `>=2j`) + `60/60 sps_1j` (`1.20M` equiv. / `57,834` ev), calibrado 100% no DAS (`noDuplicateCheck`, `<N_PV>=3.57`). Fechamento MC-truth `c_JES(|y|, pT)` (`0.917–0.956`, `DECISION-008`) corrige `+5.5%` de sobre-calibração de JES.
  - **Event Mixing 3-degraus (`mix_3tier`):** `15,138,712` doadores com `Tight JetID` (`σ_tot = 0.10733 mb`), `1,778,186` pares aceitos (`P_acc = 91.36%`), `T_eq2 = 0.075574 mb`, acordo `Data/Mix ≈ 1.00` em 10 bins de `cz10` (`dptrel`, `dphijj`).
  - **Medição Real (`sps_fit_real_data`, com `c_JES`):** `Integral` `17.6–20.7 mb` (`cz20..cz2`), `rate_B (cz10 eq2 ds) = 19.8 ± 2.0 mb` (`f_DPS = 47.9%`, `chi2/ndof = 13.4/9`, `p = 0.15`), `Model A = 15.4 ± 3.7 mb` (`chi2/ndof = 12.2/8`), `shape_fit = 14.9 ± 3.4 mb` (`chi2/ndof = 12.6/8`); `PRL Fig. 3` (`r_{15/2}(pT>25)=1.01`, `pT>30=1.09`).

---

## 2. Estrutura de Arquivos

- `configs/data_run2017h_lowpu.json.tmpl` — Template CRAB/mkNtuples para os 3 PDs de Dados `Run2017H`.
- `configs/zerobias_run2017h_lowpu.json.tmpl` — Template CRAB/mkNtuples para `/ZeroBias/Run2017H-09Aug2019_UL2017_LowPU-v1/MINIAOD` (`20–43 GeV`).
- `configs/mc_dyjets_minnlo_ul17_lowpu.json.tmpl` — Template CRAB/mkNtuples para o MC `106X UL17 LowPU`.
- `patches/patch_das_core_dps.py` — Patch idempotente (Etapa 3A) para `~/DasAnalysisSystem/Core`.
- `scripts/submit_das_crab.sh` — Renderiza os templates e executa `mkNtuples` (`--mode pilot|dryrun|submit`).
- `scripts/check_das_crab.sh` — Consulta `crab status`, `resubmit` ou `report` em todas as tasks ativas.
- `scripts/apply_das_core_dps_patch.sh` — Aplica `patch_das_core_dps.py` na branch `feature/DPS-v2` e recompila o DAS (`LCG_109`).
- `scripts/run_das_data_pipeline.sh` — Driver pós-CRAB (Dados + Dijet + MC + Mixing + `rate_B` + Control Plots).
- `src/das_to_onoff_npz.py` — Seleção física (`m.Weight()>0`, `j.Weight()>0` Tight JetID), Event Mixing quantitativo $K$-fold, leitor `Core!262` e plots `CMS Work in Progress (13 TeV)`.
- `src/plot_dijet_trigger_control.py` — Curvas de turn-on, espectro $\mathrm{d}\sigma/\mathrm{d}p_{T,j1}$ (`LowEGJet + HighEGJet` + `--zerobias-dir` 3-tier `20–500 GeV`, ajuste $p_T^{-n}$) e comparação `ZeroBias` vs `LowEGJet` turn-on.
- `src/plot_zjets_kinematic_control.py` — Plots de controle 1D Data vs MC ($M_{\mu\mu}$, $p_T^Z$, $y_Z$, $\phi_Z$, múons e jatos em inclusivo + `cz10`).
- `src/run_3tier_data_mixing.py` — Event Mixing 3-degraus por importância (`K=20`, 20 blocos), exportação `onoff_common`, plots `Data` vs `Mix` vs `MC` (10 bins + `log_dnn`) + `--replot-only` + 6 plots PRL 132 (`--prl-plots`).
- `src/plot_prl_fig2_profile.py` — Plot PRL 132 Fig. 2 ($\langle p_{T,j}^{\ell}\rangle$ vs $p_T^Z$, `0–35 GeV`) comparando Data, MC FullSim e `Z ⊕ ZeroBias` (sem viés de trigger).
- `src/run_data_sps_fit_and_r152.py` — Integração do template SPS FullSim (`MPI-OFF`), fechamento MC-truth 2D `c_JES(|y|, pT)` (`DECISION-008`), ajuste `rate_B` + `Model A` (2 parâmetros) + `shape_fit`, e extração de `PRL Fig. 3` e `r_{15/2}` subtraído de SPS.

---

## 3. Como Re-submeter ou Monitorar Jobs CRAB

### Pré-requisito (proxy Grid válido)
```bash
voms-proxy-init --rfc --voms cms -valid 192:00
```

### Rodar piloto local de 100 eventos
```bash
bash analysis/data_das/scripts/submit_das_crab.sh --target all --mode pilot
```

### Submeter produção completa no CRAB3
```bash
bash analysis/data_das/scripts/submit_das_crab.sh --target data --mode submit
bash analysis/data_das/scripts/submit_das_crab.sh --target mc   --mode submit
```

### Monitorar, reenviar falhas ou gerar relatório de luminosidade
```bash
bash analysis/data_das/scripts/check_das_crab.sh --action status
bash analysis/data_das/scripts/check_das_crab.sh --action resubmit
bash analysis/data_das/scripts/check_das_crab.sh --action report
```

---

## 4. Correções Aplicadas (Etapa 3A + Pipeline Pós-CRAB)

1. **`applyDPSskim.cc`:** corrigido `skim` → `skims`, adicionado `jetveto` (veto real de `Z+0j`), ordenação por `CorrPt()` em `applyZCut`/`applyCleanJets`, e $\Delta R(\mu, j) > 0.4$ alinhado ao `AK4PFchs`.
2. **`SingleMuon` & Economia de Disco:** pré-skim imediato `D2_preskim` (`@muonTrigger.Bit[2] == 1 && @recMuons.size() >= 2`), `applyRochesterCorr`, `applyJEScorrections`, `applyMuonSelection` (`/dev/null:NUM_...` em Dados; `muon_Z.json.gz:NUM_...` no MC), `applyDPSskim` (`Muoncut Zcut CleanJets`), e filtro `m.Weight() > 0` + propagação de `mu_sf` em `das_to_onoff_npz.py` (com `--work-dir` no EOS pessoal e limpeza automática de intermediários `< 90 GB`, além de `--only-npv1` para cross-check).
3. **`ZeroBias + LowEGJet + HighEGJet` (escada de 3 degraus):** `getTriggerCurves` → `hadd -f -T` → `getTriggerTurnons` → `applyDataNormalisation ... pt lumi -f` automáticos, costura limpa `LowEGJet`/`HighEGJet` em `133 GeV`, prova quantitativa da perda de `98.5%` e distorção `3x` em $\Delta p_T^{\mathrm{rel}}$ abaixo de `43 GeV` (`HLT15` turn-on `37–43 GeV`), e integração de `ZeroBias` (`20–43 GeV`).
4. **Calibrações complementares & auditoria `MINIAODSIM` (`Core!262`):** `applyJERsmearing` (`Summer19UL17_JRV2_MC`, efeito ~3%), filtro oficial **CMS Tight JetID (`j.Weight() > 0`)** em todos os scripts, confirmação de `HLT_HIMu17_v` (`Bit[2]`), e auditoria direta no `MINIAODSIM` explicando *vertex splitting* (`<trpu>=3.00`, `<nVtx|intpu=0>=3.08`) e modulação `cos(2φ)` (`±4%`).
5. **`applyEventMixing.cc`, `das_to_onoff_npz.py` & `run_3tier_data_mixing.py`:** veto de sobreposição $\Delta R(\mu_{\text{lado } Z}, j_{\text{lado dijet}}) < 0.4$ sem retry, reamostragem $K$-fold (`nReuse`), amostragem por importância na escada 3-degraus (`ZeroBias + LowEGJet + HighEGJet`) e normalização exata $T = \sigma_{\mathrm{sel}}(2j)\ [\mathrm{mb}]$ ($1\ \mathrm{pb} = 10^{-9}\ \mathrm{mb}$) em blocos jackknife.
6. **`getDPSobservable.cc` & `applyPVshift.cc`:** `minjetpt` respeitado, `eq2` + `ge2` nas 5 janelas $p_T^Z$, clamp `[-1, 1]` no `acos`, `Sumw2()` + pesos `w` nos `ControlPlots`, e guarda para `recPVs`/`genPVs` vazios.
