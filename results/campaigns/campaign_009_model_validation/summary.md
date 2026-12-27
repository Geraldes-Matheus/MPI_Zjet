# Campanha 009 — Validação de Modelos, `truth_v2` (`partonSystems`) e Fechamento Físico (`20M`)

**Data:** 2026-12-27  
**Amostras combinadas:** `40M ON + 40M OFF` (`2000/2000` jobs) + `74 MIX` + **`20M truth_v2`** (`1000/1000` jobs `p6000..p6999`, `156 MB` no EOS, `0` falhas)  
**Modelo nominal consolidado:** **Modelo B (`rate_B`, taxa+forma com `Cov(r_sps, p_sdps)` exata + IRLS anti-Peelle)**

---

## 1. Achados Críticos do `Origin Dump` e `truth_v2` (`partonSystems`)

- **Defeito do `status 43` (MPI-ISR) quantificado (`N = 2157` constituintes, `5k` eventos):**
  - `traceParticleOrigin()` v1 perdia **`15.84%`** do $p_T$ dos jatos para `origin == 0` (`99.0%` via `status 43`), perdendo **`18.8%`** de todo o $p_T$ de MPI (`5.51% → 6.79%`, i.e., **`+23.2%` relativos** recuperados com `pythia.partonSystems + motherList()`).
  - O desconhecido caiu para **`0.16%`** (`beam_remnant`) e `MultipartonInteractions:allowRescatter = false` no tune CP5. *(Ressalva: no dump de `5k` eventos houve `N = 3` eventos `cDPS`: `2/3` em v1 vs `3/3` em `partonSystems`.)*
- **Impacto em `20M truth_v2` (`eq2`):**
  - `f_sDPS` real é **`0.86%–3.73%`** (`cz2..cz20`), muito menor que o aparente em v1 (`6.8%–12.1%`), eliminando a dependência forte em $\alpha_{\mathrm{MC}}$.
  - **Contaminação TPS (`diff-MPI` dentro de `cat=2`):** medida diretamente em **`5.2%–8.0%`** (`92.0%–94.8%` `same-MPI` em 10M `batch1`).

---

## 2. Tabela Definitiva (`40M ON + 74 MIX + 20M truth_v2`, `eq2`)

| Janela | Verdade `truth_v2` ($\sigma_{\mathrm{eff}}^{\mathrm{cDPS}}$) | **`rate_B`** (IRLS, `Cov` exata) | **`fit_fdps sps01`** (taxa+forma) | `MB(p35)` (só forma) | `MC(IRLS)` (livre) | $f_{\mathrm{sDPS}}$ ($\alpha_{\mathrm{MC}}$) |
|---|---:|---:|---:|---:|---|---|
| **`cz20`** | **`17.03 mb`** | **`16.92 mb`** (`χ²=11.0/9, p=0.28`) | **`17.27 (-0.61/+0.66) mb`** (`p=0.30`) | `16.59 mb` (`p=0.31`) | `16.70 mb` **[GREEN]** | `3.73%` (`0.170`) |
| **`cz10`** | **`17.00 mb`** | **`17.55 mb`** (`χ²=8.6/9, p=0.47`) | **`17.72 (-0.58/+0.62) mb`** (`p=0.54`) | `15.58 mb` (`p=0.57`) | `15.62 mb` **[RED]** | `2.67%` (`0.071`) |
| **`cz5`**  | **`17.74 mb`** | **`18.56 mb`** (`χ²=6.2/9, p=0.72`) | **`18.71 (-0.74/+0.80) mb`** (`p=0.79`) | `12.79 mb` (`p=0.51`) | `12.92 mb` **[RED]** | `1.67%` (`0.033`) |
| **`cz2`**  | **`16.80 mb`** | **`16.69 mb`** (`χ²=5.7/9, p=0.77`) | **`16.66 (-1.10/+1.20) mb`** (`p=0.76`) | `12.83 mb` (`p=0.49`) | `12.83 mb` **[RED]** | `0.86%` (`0.014`) |

---

## 3. Fechamento Físico (Bloco 3 — `NB=5`, `M=10` splits, viés mediano em $g = 1/\sigma_{\mathrm{eff}}$)

- **`cz20`:** varredura `12–25 mb`: **`-0.1%` a `+0.3%`** (`rate_B`) | `Proxy R2 (dpstruth vs MIX) = +0.4%` | `Proxy R3 (β=0.25) = +0.2%`.
- **`cz10`:** varredura `12–25 mb`: **`+0.8%` a `+1.8%`** (`rate_B`) | `Proxy R2 = +0.7%` | `Proxy R3 (β=0.25) = +1.4%`.
- **`cz5`:**  varredura `12–25 mb`: **`-0.2%` a `+0.4%`** (`rate_B`) | `Proxy R2 = -0.1%` | `Proxy R3 (β=0.25) = +0.2%`.
- **`cz2`:**  varredura `12–25 mb`: **`-5.7%` a `-4.5%`** (`rate_B`) | `Proxy R2 = -10.1%` | `Proxy R3 (β=0.25) = -4.9%`.

---

## 4. Itens Prontos para Execução Rápida no `lxplus` (`ready_to_run_on_lxplus`)

- `truth_scan` + `C-reduzido` nos `20M` (suporte 22 colunas recém-adicionado);
- `rest_2d_bias_scan` (`--only-rest-2d`: grade 2D + `50` sorteios aleatórios `ON = SPS + DPS + rest` com `Proxy R1` sintético e `diff-MPI` real);
- Comparação dos ramos `common_prl` e `ak4_full` já gravados nos `20M` no EOS.
