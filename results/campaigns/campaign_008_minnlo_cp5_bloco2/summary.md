# Campanha 008 — Fechamento Estatístico e Truth Tagging (Bloco 1 + Bloco 2)

> **Amostra:** POWHEG MiNNLO `Zj` + Pythia8 **CMS CP5** (`40M ON + 40M OFF`), `74` jobs MIX (`HardQCD MPI=off`), `100` jobs Truth (`2M` eventos preservando status `21–39`).
> **Status:** Validado no nível de partícula (pronto para Bloco 3 — DAS Run 2017H + CMSSW FullSim).

---

## 1. Extração $\sigma_{\mathrm{eff}}$ (Eq. 5 PRL) & Auditoria $r_{15/2}$ com Bootstrap Pareado (`2000/2000` pares `GLOBAL_ID`)

- **Identidade algébrica confirmada:** $\max|\sigma_{\mathrm{eff}}^{cz2}/\sigma_{\mathrm{eff}}^{cz15} - r_{15/2}| = \mathbf{2.22 \times 10^{-16}}$.
- **$C_Z = 2\text{ GeV}$ (`15–50` GeV):** $\sigma_{\mathrm{eff}} = \mathbf{23.500 \pm 0.329\text{ mb}}$ (pareado vs. `0.334 mb` não pareado).
- **$C_Z = 15\text{ GeV}$ (`15–50` GeV):** $\sigma_{\mathrm{eff}} = \mathbf{19.435 \pm 0.099\text{ mb}}$ (pareado vs. `0.108 mb` não pareado, redução de ~8% pela covariância LHE).
- **Razão GLS:** $r_{15/2} = 1.2092$, $\chi^2(r_{15/2}=1) = 165.48/9$, $\chi^2(\sigma_{\mathrm{eff}}^{cz2}=\sigma_{\mathrm{eff}}^{cz15}) = 168.07/9$.

---

## 2. Event Mixing (`74` jobs) & Estabilidade da Covariância

- **Veto do lado Z alinhado ao Template Fit:** `charged R=0.5 pT>=20 |eta|<2.0` (`MIX_PRE_PT=12`, `MIX_PRE_NJ=2`, `K=10`).
- **$\sigma_{\mathrm{sel}} = 0.70525 \pm 0.00225\text{ mb}$** (`0.32%` dispersão entre jobs).
- **Sobreposição $\mu$–jato ($\Delta R < 0.5$) medida diretamente:** **`1.065% ± 0.038%`**.
- **Estabilidade `audit_mix_covariance` (`cz2 eq2`, `N = 20 → 74`):**
  - $\kappa_T$ (`rate+shape[dptrel]`): `131 (N=20) → 58.6 (34) → 40.6 (50) → 36.3 (65) → 33.2 (74)` com $\sigma_{\mathrm{eff}} = \mathbf{14.23 \pm 0.72\text{ mb}}$ (variação $< 0.5\%$).
  - $\kappa_S$ (`shape[dptrel+ds]`): `1.77e5 (N=20) → 566 (34) → 280 (50) → 215 (65) → 220 (74)` (platô atingido em `65–74` jobs).

---

## 3. Reconciliação Template Fit vs. Eq. (5) via Truth Tagging (`2M` eventos, `28.373` `>=2j`)

- **Concordância genealogia (`gen`) vs. $\Delta R<0.5$ (`dr`):** **`97.2%`** (`fthr = 0.5`).
- **Frações `eq2` (`fthr = 0.5`, `gen`):**
  - `incl`: `f_SPS = 93.2%`, `f_sDPS = 4.3%`, `f_cDPS = 2.5%`
  - `cz20`: `f_SPS = 78.1%`, `f_sDPS = 6.8%`, `f_cDPS = 15.1%`
  - `cz10`: `f_SPS = 63.4%`, `f_sDPS = 8.2%`, `f_cDPS = 28.4%`
  - `cz5`:  `f_SPS = 50.1%`, `f_sDPS = 12.1%`, `f_cDPS = 37.8%`
  - `cz2`:  `f_SPS = 44.0%`, `f_sDPS = 10.7%`, `f_cDPS = 45.3%`

| Corte (`eq2`) | Fundo `OFF` (sem soft UE) | Fundo `sps` (`cat=0` puro) | Fundo **`sps01` (`cat<=1`, soft UE + `sDPS`)** | **Verdade (`cDPS` implícito)** |
|---|---|---|---|---|
| `cz20` | `10.34 ± 0.19 mb` (`p=7e-88`) | `14.34 (+1.2/-1.0) mb` (`p=0.020`) | **`20.39 (+2.5/-2.0) mb` (`p=0.602`)** | **`19.24 mb`** |
| `cz10` | `13.01 ± 0.28 mb` (`p=7e-21`) | `17.29 (+1.4/-1.2) mb` (`p=8e-4`) | **`22.19 (+2.5/-2.0) mb` (`p=0.097`)** | **`19.19 mb`** |
| `cz5`  | `14.59 ± 0.40 mb` (`p=2e-7`)  | `18.46 (+1.8/-1.5) mb` (`p=1e-4`) | **`23.71 (+3.4/-2.6) mb` (`p=0.062`)** | **`20.26 mb`** |
| `cz2`  | `14.23 (+0.75/-0.69) mb` (`p=0.401`) | `15.97 (+2.3/-1.8) mb` (`p=0.015`) | **`22.08 (+5.6/-3.7) mb` (`p=0.134`)** | **`20.01 mb`** |

---

## 4. Testes de Closure

- **Closure estatístico (`cz2 eq2`, split disjunto `1000/1000 OFF`, `17/17 MIX`):** `f0 = 0.9976`, `z_split = +1.43`, `rate+shape[dptrel]` fecha em todos os pontos (`p = 0.349–0.621`, em $f_{\mathrm{true}}=0.70$: $14.34\text{ mb}$ vs. $15.01\text{ mb}$).
- **Closure físico (`cz10 eq2`, `f_sdps = 0.20` injetado em fit de 2 templates):** reproduz a assinatura observada no `ON` com `OFF`, gerando $\chi^2/\text{ndof} = 26.8\text{–}29.5/9$ ($p = 0.0005\text{–}0.0015$) e subestimando $\sigma_{\mathrm{eff}}$ em `16–35%`.
