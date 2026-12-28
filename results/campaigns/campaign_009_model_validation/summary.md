# Campanha 009 — Validação de Modelos, `truth_v2` (`partonSystems`) e Fechamento Físico (`20M`)

**Data:** 2026-12-28  
**Amostras combinadas:** `40M ON + 40M OFF` (`2000/2000` jobs) + `74 MIX` + **`20M truth_v2`** (`1000/1000` jobs `p6000..p6999`, `156 MB` no EOS, `0` falhas)  
**Modelo nominal consolidado:** **Modelo B (`rate_B`, taxa+forma com `Cov(r_sps, p_sdps)` exata + IRLS anti-Peelle)**

---

## 1. Achados Críticos do `Origin Dump` e `truth_v2` (`partonSystems`)

- **Defeito do `status 43` (MPI-ISR) quantificado (`N = 2157` constituintes, `5k` eventos):**
  - `traceParticleOrigin()` v1 perdia **`15.84%`** do $p_T$ dos jatos para `origin == 0` (`99.0%` via `status 43`), perdendo **`18.8%`** de todo o $p_T$ de MPI (`5.51% → 6.79%`, i.e., **`+23.2%` relativos** recuperados com `pythia.partonSystems + motherList()`).
  - O desconhecido caiu para **`0.16%`** (`beam_remnant`) e `MultipartonInteractions:allowRescatter = false` no tune CP5. *(Ressalva: no dump de `5k` eventos houve `N = 3` eventos `cDPS`: `2/3` em v1 vs `3/3` em `partonSystems`.)*
- **Impacto em `20M truth_v2` (`eq2`):**
  - `f_sDPS` real é **`0.86%–3.73%`** (`cz2..cz20`), muito menor que o aparente em v1 (`6.8%–12.1%`), eliminando a dependência forte em $\alpha_{\mathrm{MC}}$.
  - **Contaminação TPS (`diff-MPI` dentro de `cat=2` nos `20M` completos):** **`5.0%–6.1%`** em `default` (`93.9%–95.0%` `same-MPI`), **`1.0%–3.0%`** em `common_prl` e **`10.1%–13.2%`** em `ak4_full`.

---

## 2. Tabela Definitiva (`40M ON + 74 MIX + 20M truth_v2`, `eq2`)

| Janela | Verdade `truth_v2` ($\sigma_{\mathrm{eff}}^{\mathrm{cDPS}}$) | **`rate_B`** (IRLS, `Cov` exata) | **`fit_fdps sps01`** (taxa+forma) | `MB(p35)` (só forma) | `MC(IRLS)` (livre) | $f_{\mathrm{sDPS}}$ ($\alpha_{\mathrm{MC}}$) |
|---|---:|---:|---:|---:|---|---|
| **`cz20`** | **`17.03 mb`** | **`16.92 (-0.50/+0.53) mb`** (`χ²=11.0/9, p=0.28`) | **`17.27 (-0.61/+0.66) mb`** (`p=0.30`) | `16.59 mb` (`p=0.31`) | `16.70 mb` **[GREEN]** | `3.73%` (`0.170`) |
| **`cz10`** | **`17.00 mb`** | **`17.55 (-0.54/+0.57) mb`** (`χ²=8.6/9, p=0.47`) | **`17.72 (-0.58/+0.62) mb`** (`p=0.54`) | `15.58 mb` (`p=0.57`) | `15.62 mb` **[RED]** | `2.67%` (`0.071`) |
| **`cz5`**  | **`17.74 mb`** | **`18.56 (-0.70/+0.76) mb`** (`χ²=6.2/9, p=0.72`) | **`18.71 (-0.74/+0.80) mb`** (`p=0.79`) | `12.79 mb` (`p=0.51`) | `12.92 mb` **[RED]** | `1.67%` (`0.033`) |
| **`cz2`**  | **`16.80 mb`** | **`16.69 (-1.06/+1.21) mb`** (`χ²=5.7/9, p=0.77`) | **`16.66 (-1.10/+1.20) mb`** (`p=0.76`) | `12.83 mb` (`p=0.49`) | `12.83 mb` **[RED]** | `0.86%` (`0.014`) |

---

## 3. Fechamento Físico (Bloco 3 — `NB=5`, `M=10` splits, viés mediano em $g = 1/\sigma_{\mathrm{eff}}$)

- **`cz20`:** varredura `12–25 mb`: **`-0.1%` a `+0.3%`** (`rate_B`) | `Proxy R2 (dpstruth vs MIX) = +0.4%` | `Proxy R3 (β=0.25) = +0.2%`.
- **`cz10`:** varredura `12–25 mb`: **`+0.8%` a `+1.8%`** (`rate_B`) | `Proxy R2 = +0.7%` | `Proxy R3 (β=0.25) = +1.4%`.
- **`cz5`:**  varredura `12–25 mb`: **`-0.2%` a `+0.4%`** (`rate_B`) | `Proxy R2 = -0.1%` | `Proxy R3 (β=0.25) = +0.2%`.
- **`cz2`:**  varredura `12–25 mb`: **`-5.7%` a `-4.5%`** (`rate_B`) | `Proxy R2 = -10.1%` | `Proxy R3 (β=0.25) = -4.9%`.

---

## 4. Comparação Multi-Ramo (`20M truth_v2`, `eq2`) & Classificador `C-reduzido` (22 col)

| Ramo ($N_{\mathrm{ev}}$) | Janela | `SPS` | `sDPS` | `cDPS` | `same-MPI` (`diff-MPI`) |
|---|---|---:|---:|---:|---:|
| `default` (`284,363`) | `cz2` / `cz20` | `0.3870` / `0.7801` | `0.0086` / `0.0373` | `0.6044` / `0.1826` | `94.6% (5.4%)` / `93.9% (6.1%)` |
| `common_prl` (`187,770`) | `cz2` / `cz20` | `0.4788` / `0.8291` | `0.0079` / `0.0220` | `0.5132` / `0.1489` | `99.0% (1.0%)` / `97.4% (2.6%)` |
| `ak4_full` (`577,375`) | `cz2` / `cz20` | `0.2801` / `0.6519` | `0.0498` / `0.1138` | `0.6701` / `0.2343` | `89.9% (10.1%)` / `86.8% (13.2%)` |

- **`C-reduzido` (`default`):** `C2a_fisher_lda` atinge `AUC = 0.831` inclusivo (`0.839` com 6 features incluindo `dptrel_Zjj = 0.810` e `dphi_Zj1 = 0.714`), mas cai para `0.580–0.583` em `cz10` e `0.518–0.524` em `cz2` — confirmando a necessidade do `rate_B` (taxa+forma) em $p_T^Z$ baixo. `grey_zone = 2.7%`, `dr/gen = 0.621`.

---

## 5. Scan 2D + 50 Sorteios Aleatórios `ON = SPS + DPS + rest` (Inclinação por `1%` de `rest`)

| Corte | Proxy `rest` (`grid=30`, `49–50` sorteios) | **`rate_B`** (`g = 1/σ_eff`) | `MB` (só forma) | `MA` (só forma) |
|---|---|---:|---:|---:|
| **`cz2`** | `synth_tps` / `real_diffMPI` | **`+3.09%` / `+0.28%`** | `-15.89%` / `-16.30%` | `-21.67%` / `-31.09%` |
| **`cz5`** | `synth_tps` / `real_diffMPI` | **`+2.97%` / `+3.03%`** | `-0.12%` / `-1.90%` | `-15.93%` / `-8.25%` |
| **`cz10`** | `synth_tps` / `real_diffMPI` | **`+3.16%` / `+2.56%`** | `+9.50%` / `+8.36%` | `-7.87%` / `-1.32%` |
| **`cz20`** | `synth_tps` / `real_diffMPI` | **`+3.21%` / `+3.27%`** | `+3.31%` / `+3.50%` | `-0.67%` / `+0.84%` |

---

## 6. Validação `Event Mixing` vs `MC Truth cDPS` & Cross-check `CMS Veto (status 33/34)`

- **`rate_B` (`Event Mixing` vs `MC Truth cDPS`, `eq2`):** substituir a forma exata de `cat=2` pelo `Event Mixing` altera $\sigma_{\mathrm{eff}}$ em apenas **`0.0%` a `1.2%`** (`cz2`: `16.69` vs `16.90 (-1.42/+1.71) mb`; `cz5`: `18.56` vs `18.49 (-0.86/+0.94) mb`; `cz10`: `17.55` vs `17.53 (-0.62/+0.67) mb`; `cz20`: `16.92` vs `16.92 (-0.56/+0.60) mb`).
- **Cross-check `cms_veto` (status `33/34`, $p_{T,2}^{\text{párton}} \ge 20\text{ GeV}$ em $|\eta|<2.0$, `4M` ev):** `cz2 = 22.80 (-3.49/+5.02) mb` (`p=0.42`), `cz5 = 23.25 (-2.01/+2.43) mb` (`p=0.41`), `cz10 = 25.02 (-2.05/+2.45) mb` (`p=0.34`), `cz20 = 20.17 (-1.41/+1.64) mb` (`p=0.90`) — o deslocamento acima de `~17 mb` confirma que o veto simples de párton deixa eventos cDPS moles vazarem para o molde SPS.
- **Plots finais (`124` arquivos, `CMS Work in Progress (13 TeV)` em inglês):** salvos em `/eos/user/m/mgeralde/mestrado/MPI/results/campaign_009_plots_thesis/`.
