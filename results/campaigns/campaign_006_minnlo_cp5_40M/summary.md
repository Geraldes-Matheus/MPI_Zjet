# Campanha 006 — POWHEG MiNNLO `Zj` + Pythia8 CMS CP5 (40M ON / 40M OFF)

Data: 2026-12-23  
Status: Nível de partícula 100% concluído (ON/OFF, PRL Eq. 5, $r_{15/2}$, PRD 93, PRL 132, Event Mixing + Validação, Template Fit `ge2`/`eq2`). Pronto para a etapa de simulação completa CMSSW + dados reais DAS.

---

## 1. Amostras Geradas no EOS

- **Sinal Z+jatos (MiNNLO + CP5):** `2000/2000` pares ON + OFF (`39.999.999` eventos cada), `bornktmin=0.26`, $m_{\mu\mu}\in[50,130]$ GeV, `PowhegHooks` (`nFinal=-1`, `MPIveto=0`), `frac_neg_weight = 7.68% ± 0.19%`, mediana $\sigma_{\mathrm{gen}} = 2014.70\text{ pb}$, `935 GiB` no EOS.
- **Guarda `DECISION-007` (`|w| < 1e7`):** filtrados exatamente os 5 eventos com spike numérico de `ubexcess` (`36` ocorrências somadas nos 3 pipelines), garantindo fechamento de bootstrap $\sim 5\times 10^{-15}$.
- **Jatos `HardQCD:all` (Pythia8 CP5, `MPI=OFF`):** `145/145` arquivos (`13.0M` eventos) em 11 bins de $\hat{p}_T$ (`2–5` até `250–inf`), `86 GB` no EOS. Cobertura do bin mais baixo (`2–5 GeV`) em $\sigma_{\mathrm{jet}}(>15\text{ GeV})$ = **0.0%** (saturação completa).

---

## 2. Resultados — $\sigma_{\mathrm{eff}}$ pela Eq. (5) do PRL 132 (`area_sub=True`)

Seleção: $R=0.4$, $|y|<2.0$, traços carregados $p_T>0.5$, $|\eta|<2.4$, múons $p_T>27$, $|\eta|<2.5$, $66<m_{\mu\mu}<116$ GeV.

| $p_{T,j}^{\min}$ [GeV] | $\sigma_{\mathrm{jet}}$ [mb] | $\sigma_{\mathrm{eff}}$ (`cz2`) [mb] | $\sigma_{\mathrm{eff}}$ (`cz15`) [mb] |
|---:|---:|---:|---:|
| 15 | 0.3381 | 17.03 ± 0.25 | 14.10 ± 0.08 |
| 18 | 0.1932 | 18.11 ± 0.37 | 15.08 ± 0.13 |
| 20 | 0.1381 | 18.57 ± 0.47 | 15.51 ± 0.17 |
| 25 | 0.0661 | 19.44 ± 0.76 | 16.66 ± 0.30 |
| 30 | 0.0353 | 19.03 ± 1.04 | 17.26 ± 0.48 |
| 35 | 0.02036 | 20.38 ± 1.63 | 17.96 ± 0.74 |
| 40 | 0.01251 | 23.00 ± 2.74 | 17.99 ± 1.02 |
| 45 | 0.008065 | 23.65 ± 3.78 | 17.95 ± 1.35 |
| 50 | 0.005407 | 24.94 ± 5.40 | 19.44 ± 2.04 |
| 60 | 0.002663 | 29.95 ± 12.2 | 18.70 ± 3.00 |

- **Plateau GLS (`15–50 GeV`, covariância completa):**
  - **`cz2` ($p_{T,Z} < 2$ GeV):** $\sigma_{\mathrm{eff}} = \mathbf{16.68 \pm 0.244\text{ mb}}$ ($\chi^2/\mathrm{ndof} = 31.19/8$, $p = 1.3\times 10^{-4}$).
  - **`cz15` ($p_{T,Z} < 15$ GeV):** $\sigma_{\mathrm{eff}} = \mathbf{13.70 \pm 0.072\text{ mb}}$ ($\chi^2/\mathrm{ndof} = 198.57/8$, $p = 1.28\times 10^{-38}$).
- **Interpretação física:** O tune **CMS CP5** utiliza perfil de impacto *double-Gaussian* (`bProfile=2`, `coreRadius=0.7634`, `coreFraction=0.63`), produzindo um próton transversalmente mais compacto que o Monash/A14 ($\sim 30\text{ mb}$), com $\sigma_{\mathrm{eff}} \approx 17\text{–}21\text{ mb}$ próximo às medidas do CMS.

---

## 3. Resultados — Razão $r_{15/2}$ (Eq. 6 / Fig. 4 do PRL 132)

- **Com corte $|y|<2$:** média GLS (`15–50 GeV`) $= \mathbf{1.210 \pm 0.017}$ ($\chi^2(r=1) = 159.68/9$).
- **Sem corte de rapidez (estilo Fig. 4 do PRL):** média GLS (`15–50 GeV`) $= \mathbf{1.210 \pm 0.017}$ ($\chi^2(r=1) = 170.07/9$).
- **Comportamento por limiar:** para $p_{T,j}^{\min} \in [15, 20]$ GeV, $r_{15/2} \approx 1.20 \pm 0.02$; para $p_{T,j}^{\min} \ge 30$ GeV (bem acima de $C_Z = 15$ GeV), cai para $1.10\text{–}1.14 \pm 0.06\text{–}0.10$ ($\sim 1.5\sigma$ de 1.0), consistente com efeito de borda/migração de recuo SPS + *color reconnection* quando $p_{T,j}^{\min} \sim C_Z$.

---

## 4. Validação do Event Mixing (`val_merge.py`)

- **Resultado global:** `64 PASS | 3 WARN | 4 FAIL | 15 INFO` (`VAL_summary.txt`).
- **Fechamento e independência:** desvio de soma de pesos $= 4.9\times 10^{-14}$; $\sigma_{\mathrm{sel}}$ fechou em $-0.03\%$; $0$ violações de vetos; `Z-side` (`7/7 PASS`); $\sigma_{\mathrm{jet}}$ (`pT > 10..30` GeV) PASS; independência no gerador e na análise PASS em `all`, `ptz45`, `ptz15` e `ptz10`.
- **Notas sobre os 4 FAILs:** `13.011 / 192.108` (`6.77%`) eventos com peso negativo (esperado do MiNNLO NLO) e estatística limitada em `pT > 50 GeV` na amostra sem pré-filtro.

---

## 5. Template Fit ($f_{\mathrm{DPS}}$ e $\sigma_{\mathrm{eff}}$ — `fit_fdps.py`)

Com pré-filtro conservador no mixer (`MIX_K=10, MIX_PRE_PT=12, MIX_PRE_NJ=2`, $\sigma_{\mathrm{sel}} = 0.708\text{ mb}$), combinando os `2000` jobs ON, `2000` jobs OFF e `10` jobs MIX ($R=0.5$, sem subtração de área):

| Janela $p_T^Z$ | $f_{\mathrm{DPS}}$ (`ge2` / `eq2`) | $\sigma_{\mathrm{eff}}$ integral (`ge2` / `eq2`) [mb] | $\sigma_{\mathrm{eff}}$ taxa+forma (`ge2` / `eq2`) [mb] | $\chi^2/\mathrm{ndof}$ (`eq2`, taxa+forma) |
|---|---:|---:|---:|---:|
| **`cz2` (`< 2 GeV`)** | **69.7% / 71.2%** | **14.62 ± 0.93 / 14.29 ± 0.91** | **14.81 ± 0.90 / 14.47 ± 0.91** | **`16.5/9` (`p = 0.057`)** |
| **`cz5` (`< 5 GeV`)** | 59.4% / 60.3% | 13.77 ± 0.38 / 14.22 ± 0.41 | 13.89 ± 0.43 / 14.29 ± 0.47 | `47.4/9` |
| **`cz10` (`< 10 GeV`)** | 45.6% / 46.3% | 12.01 ± 0.26 / 12.60 ± 0.29 | 12.14 ± 0.28 / 12.72 ± 0.31 | `96.6/9` |
| **`cz20` (`< 20 GeV`)** | 31.1% / 31.2% | 8.72 ± 0.16 / 9.46 ± 0.18 | 9.13 ± 0.18 / 9.89 ± 0.21 | `388.5/9` |

- **Convergência entre métodos em `cz2`:** Eq. 5 ($R=0.4$ com subtração de área) dá **$16.68 \pm 0.24\text{ mb}$** e Template Fit (`eq2`, $R=0.5$ sem subtração) dá **$14.47 \pm 0.91\text{ mb}$** ($p = 0.057$) — diferença de ~2 mb consistente com o ganho de pedestal em cone maior sem subtração de área.

---

## 6. Localização dos Gráficos Gerados no `lxplus`

Todos em `$PROJECT_BASE/results/minnlo_cp5_40M/`:
- `sigma_eff_cz2/sigma_eff_extraction_cz2.png`
- `sigma_eff_cz15/sigma_eff_extraction_cz15.png`
- `r152/r152.png` e `r152/fig4_paper_style.png`
- `prd/`: `ZJ_ZToMuMu_M60To120GeV_PowhegPythia8_MPIObs_ONxOFF_PRD.png` + 6 plots individuais (`inclusive`/`enhanced` × `multiplicity`, `delta_pt_rel`, `delta_s`)
- `prl/`: `PYPH_Zj_Fig2_Profile.png`, `PYPH_Zj_Fig3_Cumulative.png`, `PYPH_Zj_Fig4_r15_2.png`, `PYPH_Zj_Fig5_DeltaPhi.png`, `PYPH_Zj_Fig6_PRL_stacked.png`, `PYPH_Zj_Fig7_PRL_stacked_highpt.png`
- `mixing_validation/`: `VAL_summary.txt`, `VAL_summary.json`, `VAL_{zside,dijet,closure,combined}_*.png`
- `dps_template_fit_ge2/` e `dps_template_fit_eq2/`: `fit_v3_cz{2,5,10,20}_{ge2,eq2}.png` e `fit_v3_results_all_{ge2,eq2}.json`
