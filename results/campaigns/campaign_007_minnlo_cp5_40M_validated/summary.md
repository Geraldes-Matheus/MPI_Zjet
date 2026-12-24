# Campanha 007 — POWHEG MiNNLO + Pythia8 CMS CP5 (40M) — Nível de Partícula Validado

**Data:** 2026-12-24  
**Status:** `validated` (nível de partícula completo e auditado; pronto para ponte com CMSSW FullSim e Dados Reais)  
**Amostras:**
- Z+jets (ON / OFF): `2000/2000` pares (`39.999.999` eventos cada), guarda `|w| < 1e7` (`DECISION-007`).
- $\sigma_{\mathrm{jet}}$ (Eq. 5 PRL): `100` arquivos `HardQCD:all` CMS CP5 **`MPI=on`** (`10` bins `5-10..250-inf`, `8.5M` eventos).
- Event Mixing & Template Fit: `34` jobs MIX independentes (`MiNNLO OFF` + `HardQCD MPI=off` em `9` bins `10-15..250-inf`), `MIX_K=10, MIX_PRE_PT=12, MIX_PRE_NJ=2`.

---

## 1. Comparação Direta: Campanha 006 vs Campanha 007

| Medida / Verificação | Campanha 006 (Baseline) | Campanha 007 (Validada) | Ganho / Resolução |
|---|---|---|---|
| **Auditoria pré-filtro** (`R=0.4` full > 12 vs `R=0.5` chg ≥ 20) | Não executada | `347.534 / 347.534` → **eff = `100.0000%`, viés = `0.0000%`** | Zero viés geométrico |
| **Validação Event Mixing** | `64 PASS \| 3 WARN \| 4 FAIL` (sem pré-filtro) | **`72 PASS \| 7 WARN \| 0 FAIL \| 16 INFO`** (`prefilt=1`, `34` jobs MIX) | `0 FAIL`; pesos NLO (`6.79%`) como `INFO` |
| **Eq. (5) `cz2` ($p_T^Z < 2$ GeV)** | `16.68 ± 0.24 mb` (`p=1.3e-4`, `MPI=off`, Peelle) | **`23.54 ± 0.33 mb` (`chi2=11.61/8, p=0.17`, `MPI=on`)** | **Platô limpo**, sem *Peelle's Puzzle* |
| **Eq. (5) `cz15` ($p_T^Z < 15$ GeV)** | `13.70 ± 0.07 mb` (`p=1.3e-38`, `MPI=off`) | **`19.44 ± 0.11 mb` (`chi2=10.90/8, p=0.207`, `MPI=on`)** | **Platô limpo até 60 GeV** |
| **Template Fit `cz2 eq2`** (`rate+shape[dptrel]`) | `14.47 (-0.87/+0.94) mb`, `p=0.057` (`10` MIX) | **`14.84 (-0.75/+0.82) mb`, `f_DPS=71.1%`, `chi2=10.2/9, p=0.333`** | Jackknife completo (`34` MIX) |
| **Template Fit `cz2 ge2`** (`rate+shape[dptrel]`) | `14.81 ± 0.90 mb`, `p=0.011` (`10` MIX) | **`14.63 (-0.72/+0.78) mb`, `f_DPS=69.2%`, `chi2=15.6/9, p=0.077`** | Jackknife completo (`34` MIX) |

---

## 2. Notas Físicas para a Dissertação

1. **Resolução do *Peelle's Pertinent Puzzle* na Eq. (5):**  
   Com `HardQCD MPI=off` na Campanha 006, o denominador $\langle n(p_{T,j}^{\min})\rangle_{\mathrm{pure}}$ em `15–25` GeV incluía o pedestal/flutuação residual de UE presente em eventos `Z+jets MPI=on`, enquanto o numerador $\sigma_{\mathrm{jet}}$ não incluía MPI. Ao usar `HardQCD MPI=on` (como especificado no PRL 132), o UE se cancela entre numerador e denominador e $\sigma_{\mathrm{eff}}(p_{T,j}^{\min})$ torna-se plano entre `15` e `50–60` GeV (`p = 0.17` em `cz2` e `p = 0.207` em `cz15`).
2. **Relação quantitativa entre Eq. (5) (`~23.5 mb`) e Template Fit (`~14.8 mb`):**  
   A diferença não é inconsistência de implementação: a Eq. (5) usa `HardQCD MPI=on` e jatos `R=0.4` com subtração de área, ao passo que o Template Fit usa o pool de parceiros `HardQCD MPI=off` e jatos carregados `R=0.5` sem subtração de área (quando a Eq. (5) foi avaliada com `MPI=off`, resultou em `~17 mb`, na mesma escala).
3. **Fechamento do Event Mixing pré-filtrado (`prefilt=1`):**  
   Fechamento de pesos em `8.2e-14`, fechamento de $\sigma_{\mathrm{sel}}$ em `+0.04%` (`z = +0.5`), razão $\sigma_{\mathrm{jet}}(\text{mix}/\text{dijet}) = 1.0000 \pm 0.0016$ em $p_T > 20$ GeV, `7/7` distribuições Z-side PASS, `6/6` distribuições dijet-side PASS, e fatorização 2D (`ptz15`) com $\chi^2/\mathrm{ndof} = 7.2/28$.
