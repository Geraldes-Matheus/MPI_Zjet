# Definições Físicas e Seleções

Este documento centraliza as definições físicas, seleções de objetos e formulações matemáticas utilizadas nos diferentes pipelines do projeto `MPI_Zjet`. Resultados provenientes de campanhas com seleções distintas **não devem ser comparados diretamente** sem registrar explicitamente suas diferenças.

---

## 1. Seleções por Pipeline

| Parâmetro | `sigma_eff_prl` / `prl_observables` (PRL 132, 041901) | `event_mixing` / `dps_template_fit` / `prd_observables` |
|---|---|---|
| Múons ($p_T^{\min}$, $\|\eta\|$) | $p_T > 27\text{ GeV}$, $\|\eta\| < 2.5$ (ou $20\text{ GeV}$ dependendo da campanha; verificar `metadata.json`) | $p_T > 20\text{ GeV}$, $\|\eta\| < 2.5$ |
| Janela $m_{\mu\mu}$ | $66 < m_{\mu\mu} < 116\text{ GeV}$ | $60 < m_{\mu\mu} < 120\text{ GeV}$ |
| Algoritmo de jatos | Anti-$k_T$, $R = 0.4$ (partículas carregadas) | Anti-$k_T$, $R = 0.5$ (partículas carregadas; ou $R=0.4$ em campanhas específicas) |
| Constituintes (tracks) | $p_T > 0.5\text{ GeV}$, $\|\eta\| < 2.4$ | Sem corte explícito adicional de $p_T$ no worker padrão (ou $p_T > 0.5\text{ GeV}$ se parametrizado) |
| Aceitação de jatos | $\|y\| < 2.0$ (Eq. 5; Fig. 4 do PRL não aplica corte em $\|y_j\|$) | $\|\eta\| < 2.0$ (observáveis); $\|y\| < 2.0$ (`njets_above`) |
| Janelas de $p_T^Z$ | `cz2` ($< 2\text{ GeV}$), `cz15` ($< 15\text{ GeV}$) | `cz2` ($< 2\text{ GeV}$), `cz10` ($< 10\text{ GeV}$), `cz15` ($< 15\text{ GeV}$), inclusiva |

> [!IMPORTANT]
> As diferenças entre $R=0.4$ vs $R=0.5$ e $p_T^\mu > 27$ vs $20\text{ GeV}$ refletem adaptações a diferentes referências (PRL 132 vs PRD 93 / CMS). Toda campanha em `results/campaigns/` deve registrar esses parâmetros em `metadata.json`.

---

## 2. Subtração ON − OFF e Eq. (5) do PRL 132, 041901 (2024)

Seguindo Andersen et al. (*PRL* 132, 041901, 2024):

- **Número médio puro de jatos de MPI por evento $Z$** em cada janela $p_T^Z < C_Z$:
  $$\langle n(p_{T,\min}^j) \rangle_{\text{MPI-puro}} = \frac{N_{\text{jets}}^{\text{ON}}(p_T^j > p_{T,\min}^j)}{N_Z^{\text{ON}}} - \frac{N_{\text{jets}}^{\text{OFF}}(p_T^j > p_{T,\min}^j)}{N_Z^{\text{OFF}}}$$
- **Seção de choque efetiva** (Eq. 5):
  $$\sigma_{\mathrm{eff}}(p_{T,\min}^j) = \frac{\sigma_{\mathrm{jet}}(> p_{T,\min}^j)}{\langle n(p_{T,\min}^j) \rangle_{\text{MPI-puro}}}$$
  onde $\sigma_{\mathrm{jet}}$ é obtida da amostra de referência HardQCD / min-bias.
- **Razão de teste da pocket formula** (Eq. 6 / Fig. 4):
  $$r_{15/2} = \frac{\langle n(p_{T,\min}^j) \rangle_{\text{MPI-puro}}(C_Z = 15\text{ GeV})}{\langle n(p_{T,\min}^j) \rangle_{\text{MPI-puro}}(C_Z = 2\text{ GeV})}$$
  - Pela pocket formula, $r_{15/2} = 1$.
  - No PRL, desvios de ~25–30% em `dShower` são atribuídos à **interconexão perturbativa** ($g \to q\bar{q}$), não à reconexão de cor não-perturbativa; a consistência com $1$ no artigo refere-se a Pythia8 + MiNNLO.
  - Na Fig. 4 do PRL não há corte em $|y_j|$; na Fig. 5, os jatos carregados ($p_T > 0.5\text{ GeV}$, $|\eta| < 2.4$) satisfazem $\sqrt{p_{T1} p_{T2}} > 9 f_{\mathrm{chg}}$ (com $f_{\mathrm{chg}} = 0.65$) e $p_{T2} > 0.6\, p_{T1}$.

---

## 3. Pocket Formula e Consistência de Multiplicidade (`ge2` vs `eq2`)

A pocket formula para dois espalhamentos independentes ($A \neq B$, sem fator $1/2$) é:
$$\sigma_{AB} = \frac{\sigma_A \cdot \sigma_B}{\sigma_{\mathrm{eff}}}$$

Em termos da razão de taxas $R = N_Z / N_{Z+\text{dijet}}$ e da fração de DPS $f_{\mathrm{DPS}}$:
$$\sigma_{\mathrm{eff}} = \frac{\sigma_B}{f_{\mathrm{DPS}} \cdot \epsilon} = \frac{R}{f_{\mathrm{DPS}}} \cdot \sigma_B, \quad \epsilon = \frac{N_{Z+\text{dijet}}}{N_Z} = \frac{1}{R}$$

> [!CAUTION]
> **Consistência obrigatória (`DECISION-001`):** $R$, $\sigma_B$ e $f_{\mathrm{DPS}}$ **devem usar exatamente a mesma definição de multiplicidade de jatos**:
> - Modo **`ge2`** ($\ge 2$ jatos acima do limiar): usa $R_{\ge 2}$, $\sigma_B(\ge 2\text{ jatos})$ (`E2`) e $f_{\mathrm{DPS}}(\ge 2)$.
> - Modo **`eq2`** ($= 2$ jatos acima do limiar): usa $R_{=2}$, $\sigma_B(=2\text{ jatos})$ (`E2_excl`) e $f_{\mathrm{DPS}}(=2)$.
> Misturar $R_{=2}$ com $f_{\mathrm{DPS}}(\ge 2)$ introduz um viés sistemático da ordem de ~7%.

---

## 4. Observáveis Sensíveis a DPS (PRD 93, 054019, 2016)

Seguindo Kumar, Bansal, Bansal e Singh (*PRD* 93, 054019, 2016):

- **$\Delta p_T^{\mathrm{rel}}(j_1, j_2)$:**
  $$\Delta p_T^{\mathrm{rel}}(j_1, j_2) = \frac{|\vec{p}_{T,j_1} + \vec{p}_{T,j_2}|}{|\vec{p}_{T,j_1}| + |\vec{p}_{T,j_2}|}$$
- **$\Delta S(Z, \text{dijet})$:**
  $$\Delta S = \arccos\left( \frac{\vec{p}_T^{\,Z} \cdot \vec{p}_T^{\,\text{dijet}}}{|\vec{p}_T^{\,Z}|\,|\vec{p}_T^{\,\text{dijet}}|} \right), \quad \vec{p}_T^{\,\text{dijet}} = \vec{p}_{T,j_1} + \vec{p}_{T,j_2}$$
- **$\Delta\phi_{12}$:** diferença azimutal $|\Delta\phi(j_1, j_2)| \in [0, \pi]$ entre os dois jatos líderes (pico em $\pi$ para 2HS back-to-back; componente plano associado a 3HS).

---

## 5. Event Mixing e Separação 2HS / 3HS

- **Event Mixing (`analysis/event_mixing/`):** combina um evento $Z \to \mu\mu$ com veto de jatos ($Z$-only) e um evento dijet independente de HardQCD com veto de múons (dijet-only), gerando o template sintético de DPS (2HS puro, sem correlação entre os dois espalhamentos).
- **Separação 3HS $\times$ 2HS (estudo exploratório):** usa template plano em $\Delta\phi_{12}$ para triplo espalhamento, com razão esperada $\gamma/\beta \approx \frac{1}{2}\sigma_{1j}^2 / (\sigma_{\mathrm{eff}}\,\sigma_{2j}) < 1\%$.

---

## 6. Referências Científicas

1. **R. Kumar, M. Bansal, S. Bansal, J. B. Singh**, *Phys. Rev. D* **93**, 054019 (2016) — observáveis $\Delta p_T^{\mathrm{rel}}$, $\Delta S$ e efeito de $p_T^Z < 10\text{ GeV}$.
2. **J. R. Andersen et al.**, *Phys. Rev. Lett.* **132**, 041901 (2024) (+ Supplementary Material) — Eq. (5), $r_{15/2}$ (Fig. 4) e $\Delta\phi_{12}$ (Fig. 5).
3. **CMS Collaboration**, *JHEP* **10** (2021) 176, `arXiv:2105.14511` — *"Study of Z boson plus jets events using variables sensitive to double-parton scattering in pp collisions at 13 TeV"*.
4. **M. Geralde** (CERN Summer Student Report, 12 Sep 2025) — *"Study of multiple parton interactions in Z+jets events using an event mixing technique"*.
