# Auditoria da Literatura sobre DPS / $\sigma_{\mathrm{eff}}$ e Decisões Metodológicas

> **Propósito:** Consolidar as lições práticas dos 14 artigos auditados (experimentos ATLAS/CMS e teoria de dPDFs/MPI) cruzadas com o código atual do projeto e os resultados da **Campanha 007** (`MiNNLO + CMS CP5`, 40M ON / 40M OFF).
> **Regra de governança:** *Reproduzido ≠ Validado ≠ Aprovado para Dissertação.*

---

## 1. Resumo dos 14 Artigos Auditados

### 1.1 Medições experimentais de DPS e $\sigma_{\mathrm{eff}}$ (6 artigos)

| Artigo | Canal / Energia / Lumi | Método de extração de $\sigma_{\mathrm{eff}}$ | O que fazem que ainda **não** fazemos | Veredito |
|---|---|---|---|---|
| **ATLAS $W+2j$** (`1301.6872v3`, NJP 2013) | $W(\to e\nu,\mu\nu)+2j$ exclusivo, 7 TeV, $36\text{ pb}^{-1}$ ($p_T>20$, $|y|<2.8$, $R=0.4$) | Template fit em $\Delta_{\mathrm{jets}}^{\mathrm{n}} = \frac{\|\vec p_T^{j_1}+\vec p_T^{j_2}\|}{p_T^{j_1}+p_T^{j_2}}$ (cruzado com $\Delta_{\mathrm{jets}}$). **SPS:** Alpgen+Herwig+Jimmy removendo $\ge 2$ pártons secundários $p_T>15\text{ GeV}$ (**soft MPI mantido**). **DPS:** dijet exclusivo de dados low-PU. Resultado: $f_{\mathrm{DP}}=0.08\pm0.01\pm0.02$, $\sigma_{\mathrm{eff}}=15\pm3^{+5}_{-3}\text{ mb}$. | Excluem $\Delta_{\mathrm{jets}}^{\mathrm{n}} > 0.93$ (splitting colinear do shower); fator de correção $\ell$–jato ($0.96$) no Template B; correção explícita de PU ($1.17\pm0.15$); closure detector vs. párton; unfolding Bayesiano; scan Fig. 5 provando que desligar soft MPI subestima $f_{\mathrm{DP}}$. | **Adotar** (closure, sobreposição $\mu$–jato e SPS com soft MPI na fase FullSim/Dados). |
| **CMS $W+2j$** (`1312.5729v2`, JHEP 2014) — **referência principal** | $W(\to\mu\nu)+2j$ exclusivo, 7 TeV, $5\text{ fb}^{-1}$ ($p_T>20$, $|\eta|<2.0$, $R=0.5$ area-sub + $\beta>0.4$) | Unfolding Bayesiano+SVD **antes** do fit. **DPS:** event mixing $W+0j$ + dijet (cruzado com mixing de dados, `SecondHard` e MPI-off). **SPS:** MG5+Pythia8 **mantendo soft MPI** e vetando só **2 pártons MPI (status 31–39) em $|\eta|<2.0$**. Fit ML **simultâneo** em $\Delta^{\mathrm{rel}}p_T$ e $\Delta S$. Resultado: $f_{\mathrm{DPS}}=0.055\pm0.002\pm0.014$, $\sigma_{\mathrm{eff}}=20.7\pm0.8\pm6.6\text{ mb}$ (SPS = 21% syst). | SPS mantendo soft MPI e vetando status 31–39 (Fig. 5); fit simultâneo $\Delta^{\mathrm{rel}}p_T+\Delta S$; teste de fechamento variando frações em pseudo-dados; verificação de que exclusivo vs. inclusivo muda $\sigma_{\mathrm{eff}}$ em 2–3% e TPS $< 1\%$. | **Adotar** (closure em pseudo-dados, SPS via status 31–39 na subamostra truth/FullSim e variação de SPS como sistemática). |
| **CMS 4-jatos low-$p_T$** (`2109.13822v2`, JHEP 2022) | 4-jatos, 13 TeV, $42\text{ nb}^{-1}$ ($\langle\mu\rangle=1.3$, $N_{\mathrm{PV}}=1$) | TUnfold. **DPS:** mixing de dados single-jet vetando $R_{ij}<0.4$. **SPS:** vetando pártons MPI $p_T>20\text{ GeV}$ em **10 modelos SPS** (P8 CP5, H7 CH3, MG5 LO/NLO, POWHEG $2\to2/2\to3$). Fit em $\Delta S$: $\sigma_{\mathrm{eff}}$ varia de **7.3 a 16.3 mb** (12.9 mb em POWHEG $2\to3$+CP5). | Publicam faixa por modelo SPS em vez de número único; mostram que $\Delta S$ é menos sensível ao ordenamento do shower que ângulos individuais; seleção $N_{\mathrm{PV}}=1$ em dados low-PU (análogo ao Run 2017H). | **Adotar na fase Dados/Sistemáticas** ($N_{\mathrm{PV}}=1$ como controle + variação SPS). |
| **CMS $\Upsilon(1S)+Z$** (`2602.02770v2`, PRL 2026) | $\Upsilon(1S)+Z$, 13 TeV, $138\text{ fb}^{-1}$ | Normalização a $Z\to 4\mu$ (2.7% syst). Fit 2D de massa + sPlot → KDE 2D $(\Delta y,\Delta\phi)$ → $f_{\mathrm{DPS}}=0.95\pm0.25$, $\sigma_{\mathrm{eff}}=13.0^{+7.7}_{-3.4}\text{ mb}$. Medida diferencial em $p_T^\Upsilon$ e $p_T^Z$. | Propagação assimétrica via $1/\sigma_{\mathrm{eff}}$ (já equivalente ao nosso `fit_fdps.py`); medida diferencial em $p_T^Z$ (esperada plana, pois escala vem de $m_Z$). | **Apenas citação/discussão.** |
| **CMS $W^\pm W^\pm$** (`PhysRevLett.131.091803`, PRL 2023) | $W^\pm W^\pm$, 13 TeV, $138\text{ fb}^{-1}$ | 2 BDTs em 13 bins, fit ML simultâneo com CRs $WZ/ZZ$ + Barlow–Beeston-lite. $\sigma_{\mathrm{eff}}=12.2^{+2.9}_{-2.2}\text{ mb}$ ($6.2\sigma$). | BDT multivariado + Barlow–Beeston-lite; revisão $\sigma_{\mathrm{eff}} \in [2,10]\text{ mb}$ (glúons) vs. $[10,25]\text{ mb}$ (quarks). | **Apenas citação** (já temos $>20\sigma$ com observáveis interpretáveis e jackknife). |
| **ATLAS $4\ell$** (`1811.11094v2`, PLB 2019) | $4\ell$, 8 TeV, $20.2\text{ fb}^{-1}$ | 21 variáveis → MLP ANN → profile likelihood + $\text{CL}_s$: $f_{\mathrm{DPS}}<0.042$, $\sigma_{\mathrm{eff}}>1.0\text{ mb}$ (95% CL). Overlay dilepton ($|\Delta z|<1\text{ cm}$) e injeção $f_{\mathrm{DPS}}^{\text{parton}} \in [0.01,0.30]$ (fecha em 2%). | Teste de fechamento por injeção de múltiplos $f_{\mathrm{DPS}}^{\mathrm{true}}$; limite $\text{CL}_s$. | **Adotar só a injeção multi-ponto de $f_{\mathrm{DPS}}^{\mathrm{true}}$** (descartar ANN e $\text{CL}_s$). |

### 1.2 Observáveis em $Z+$jatos (2 artigos)

| Artigo | Conteúdo | O que fazem que ainda **não** fazemos | Veredito |
|---|---|---|---|
| **Kumar et al.** (`PhysRevD.93.054019`, 2016) | Base de `prd_observables`: POWHEG+Pythia8 $Z+$jatos, ganho de 3–4× em $p_T^Z<10\text{ GeV}$. | Nada — já reproduzido em MiNNLO+CP5. | **Já coberto.** |
| **CMS $Z+$jatos DPS** (`2105.14511v2`, JHEP 2021) — **crucial para 2017H** | $Z(\to\mu\mu)+\ge1j$ e $+\ge2j$, 13 TeV, $35.9\text{ fb}^{-1}$ ($R=0.4$, $p_T^j>20$, $|\eta^j|<2.4$, $p_T^\mu>27$, $70<m_{\mu\mu}<110\text{ GeV}$). TUnfold sem regularização, CR $t\bar t$ ($e\mu$). Mostra que MG5 NLO + **CP5** superestima low-$\Delta_{\mathrm{rel}}p_T$ em até 20% e desvia ~15% em low-$\Delta\phi$ (CP5 MPI-off falha em até 50%). | **Distribuições normalizadas por área** (sistemática cai de 8–14% para **1–7%**); múons *dressed* ($\Delta R<0.1$); remoção explícita de sobreposição $\mu$–jato; benchmark direto de CP5 em dados de $Z+\ge2j$. | **Adotar na fase Dados Reais (2017H)** (ressalvando que a redução no fit exige propagar covariâncias normalizadas). |

### 1.3 Teoria, fenomenologia e revisões (6 artigos)

| Artigo | Conteúdo | Relevância prática para o projeto | Veredito |
|---|---|---|---|
| **Andersen et al. + Suplemento** (`PhysRevLett.132.041901`, 2024) | Base de `sigma_eff_prl` e `prl_observables`. O suplemento mostra menor pureza MPI e maior interconexão/$1\to2$ em $10<p_T^Z<15\text{ GeV}$. | Analisar sub-janelas exclusivas $p_T^Z<2$, $2<p_T^Z<10$ e $10<p_T^Z<15\text{ GeV}$ antes de reconstruir a cumulativa. | **Adotar agora (Bloco 1).** |
| **Rinaldi et al.** (`1506.05742v1`, 2015) | Modelo *light-front* + evolução QCD: $\sigma_{\mathrm{eff}}(x_1,x_2,Q^2)$ varia até 100% na região de valência por vínculo $x_1+x_2\le 1$ e correlações; limite fatorado $\sim 10.9\text{ mb}$. | Base teórica para dependência em $x$ das dPDFs e de $\sigma_{\mathrm{eff}}$. | **Apenas citação/capítulo teórico.** |
| **Staszewski** (`1703.04317v1`, 2017) | Modelo Poissoniano no parâmetro de impacto $P(n;b)$: *pocket formula* falha quando $\sigma_{\mathrm{inc}} \gtrsim \text{alguns mb}$, mas funciona para ocupação baixa. | Justificar via grandeza adimensional $\mu \sim \sigma_{\mathrm{sel}}/\sigma_{\mathrm{eff}} \simeq 0.705/14.84 \approx 0.048$ (ressalvando que a razão integrada não substitui o perfil em $b$ em toda cinemática). | **Citação metodológica.** |
| **Revisão ATLAS DPS** (`1704.00059v1`, Lobodzinska 2017) | Resume 5 análises do ATLAS. Na Seção 6 (4-jatos), separa **cDPS** (2+2) de **sDPS (3+1)**, achando **sDPS = 40% de $f_{\mathrm{DPS}}$**. | Inspira a hipótese testável de **sDPS (`1j_SPS + 1j_MPI`)** em $Z+2j$ quando $C_Z$ cresce (`cz5/cz10/cz20`). | **Hipótese física testável (Bloco 2).** |
| **Tese DESY Kasemets** (`desy-thesis-13-035`, 2013) | dPDFs: correlações de spin/cor/sabor, supressão de Sudakov de interferências de cor em $Q\sim m_Z$ (Fig. 2.9), double-DGLAP (Fig. 5.8) e dupla contagem $1v1/2v1$ vs. SPS. | Referência teórica limpa para Introdução/Teoria da dissertação. | **Apenas revisão teórica.** |

---

## 2. Correções e Decisões Técnicas Consolidadas

1. **ATLAS $W+2j$ (`1301.6872v3`):** O observável é $\Delta_{\mathrm{jets}}^{\mathrm{n}} = |\vec p_T^{j_1}+\vec p_T^{j_2}|/(p_T^{j_1}+p_T^{j_2})$ (não $\Delta_{n_{\mathrm{jets}}}$) e o ajuste principal exclui $\Delta_{\mathrm{jets}}^{\mathrm{n}} > 0.93$.
2. **Identidade algébrica Eq. (5) vs. $r_{15/2}$:** Na mesma definição de jatos e mesma $\sigma_{\mathrm{jet}}$, vale exatamente $r_{15/2} = \sigma_{\mathrm{eff}}(C_Z=2)/\sigma_{\mathrm{eff}}(C_Z=15)$. Na Campanha 007 (`ana_sigma_eff_worker.py`, track-jets carregados `R=0.4`, `AREA_SUB=1`, `15–50 GeV`), $23.54/19.44 = 1.211 \equiv r_{15/2}^{\mathrm{track}} = 1.210\pm0.017$. Já `prl_observables` Fig. 4 (`~1.00 ± 0.06` em `40–60 GeV`) usa **full-jets** (`len(mu)>=2`). A comparação ponto a ponto com matriz de covariância comum é obrigatória para isolar efeitos de definição de jato vs. faixa de $p_T^{j,\min}$.
3. **sDPS (`1j_SPS + 1j_MPI`) como hipótese testável:** Não assumir sDPS como explicação única já estabelecida para a queda de $\sigma_{\mathrm{eff}}$ e aumento de $\chi^2$ em `cz5/cz10/cz20`; concorrem modelo SPS, ISR adicional, interconexão perturbativa (PRL 2024) e aceitação. Deve ser testada via *closure físico* (injetando SPS + sDPS + cDPS em fit de 2 templates).
4. **Não-universalidade de $\sigma_{\mathrm{eff}}$:** Separar (i) cálculo teórico dependente de $x$ (Rinaldi), (ii) correlações em dPDFs (Kasemets), e (iii) medidas experimentais em outros canais ($W^\pm W^\pm$, $\Upsilon+Z$), que permanecem compatíveis dentro das incertezas.
5. **CMSSW FullSim e status 31–39 (decisão arquitetural):**
   - `shower_minnlo_cp5_hepmc.cc` comprime o evento via `popBack()` preservando apenas `isFinal()`. Logo, `step0_GEN_cfg.py` (`MCFileSource`) **não** recupera status 31–39 nem garante preservação de pesos `pwg-rwl` para variações $\mu_R/\mu_F$.
   - **Solução para Template SPS no nível de partícula (Bloco 2):** produção dedicada de ~1–2M eventos `MiNNLO+Pythia8 CP5` salvando tagging de pártons MPI antes de `popBack()` e separando `cat0` (**SPS**), `cat1` (**sDPS**) e `cat2` (**cDPS**) em `sps_to_npz.py`, validando contra genealogia completa e variando `fthr`.
   - **Solução para CMSSW FullSim (Bloco 3):** avaliar `ExternalLHEProducer` + `Pythia8HadronizerFilter` diretamente do gridpack/LHE caso precisemos de `GenParticles` completos (status 31–39) e `LHEEventProduct` ($\mu_R/\mu_F$) no FullSim.
6. **Escopo descartado:** Sem BDT/ANN (`W±W±`, `4l`), sem `sPlot`/`Z→4μ` (`Υ+Z`), sem `CL_s` (`4l`), e sem implementação de código teórico de dPDFs/Light-Front.

---

## 3. Mapa de Prioridades Acordado

- **Bloco 1 (sem nova produção em larga escala):**
  1. Bootstrap pareado ON/OFF explícito por `GLOBAL_ID` (`analysis/common/statistics/bootstrap.py` e `analysis/sigma_eff_prl/src/`).
  2. Auditoria ponto a ponto Eq. (5) vs. $r_{15/2}$ + sub-janelas exclusivas de $p_T^Z$ (`<2`, `2–10`, `10–15` GeV) + validação de bins $\hat p_T$ do `HardQCD MPI=on` (`audit_sigeff_r152.py`).
  3. Alinhamento do veto do lado Z no `mix_events_worker.py` (`charged`, `R=0.5`, `pT>=20`, `|eta|<2.0`) + verificação de sobreposição $\mu$–jato + seleção fiducial comum configurável em `ana_onoffmix_worker_v2.py`.
  4. Teste de *closure* estatístico em pseudo-dados disjuntos (`closure_test.py`, $f_{\mathrm{DPS}}^{\mathrm{true}} \in \{0.1, 0.3, 0.5, 0.7\}$).
- **Bloco 2 (subamostra dedicada ~1–2M + estabilidade MIX):**
  - Tagging de pártons MPI antes de `popBack()`, separação `SPS/sDPS/cDPS`, *closure físico* (3 componentes em fit de 2 templates) e expansão MIX para 65–80 jobs (autovalores, número de condição, estabilidade 34/50/65+).
- **Bloco 3 (Dados Reais 2017H Low-PU & CMSSW FullSim):**
  - Auditoria Summer Student 2025 (`DAS`), FullSim UL2017 Low-PU, controle $N_{\mathrm{PV}}=1$, normalização por área preservando covariância e sistemáticas de modelo SPS.
