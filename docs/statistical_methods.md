# Métodos Estatísticos e Propagação de Incertezas

Este documento descreve os estimadores estatísticos, o tratamento de pesos, bootstrap/jackknife e propagação de incertezas implementados em `analysis/common/statistics/`, `analysis/sigma_eff_prl/` e `analysis/dps_template_fit/`.

---

## 1. Tratamento de Pesos e $N_{\mathrm{eff}}$

Para amostras ponderadas (como POWHEG+Pythia8 ou HardQCD em bins de $\hat{p}_T$):
- Soma de pesos: $W = \sum_i w_i$, soma dos quadrados: $W_2 = \sum_i w_i^2$.
- Número efetivo de eventos:
  $$N_{\mathrm{eff}} = \frac{\left(\sum_i w_i\right)^2}{\sum_i w_i^2}$$
- Para contagens de jatos por evento ($n_i$ jatos no evento $i$ com peso $w_i$), a variância correta da soma ponderada $\sum_i w_i n_i$ usa $\sum_i (w_i n_i)^2$ (e $\mathrm{Cov}(\sum w_i n_i, \sum w_i)$ quando há correlação entre numerador e denominador na mesma amostra).

---

## 2. Bootstrap / Jackknife por Job e GLS (`sigma_eff_prl`)

- Nos workers de `sigma_eff_prl`, as somas parciais são acumuladas **por job** (sub-amostra independente) para permitir reamostragem bootstrap/jackknife preservando a estrutura de blocos.
- **Platô de $\sigma_{\mathrm{eff}}$ e $r_{15/2}$:** o ajuste constante no platô (ex.: $20 \le p_{T,\min}^j \le 50\text{ GeV}$ ou $20 \le p_{T,\min}^j \le 60\text{ GeV}$) utiliza **Generalized Least Squares (GLS)** com a matriz de covariância completa $C$ entre os pontos da grade de $p_{T,\min}^j$, pois os mesmos eventos contribuem cumulativamente para múltiplos limiares.
- **Correlação `cz2` vs `cz15` em $r_{15/2}$:** como a janela `cz2` ($p_T^Z < 2\text{ GeV}$) é um **subconjunto estrito** de `cz15` ($p_T^Z < 15\text{ GeV}$), os dois numeradores são correlacionados. O módulo `prl_stats_utils.py` calcula a covariância conjunta via bootstrap pareado por job antes de formar $r_{15/2}$ e testar $\chi^2(r = 1)$.

---

## 3. Template Fit de $f_{\mathrm{DPS}}$ (`dps_template_fit`)

### 3.1 Modelo e Estimadores

O modelo de mistura de templates para um observável ($\Delta S$, $\Delta p_T^{\mathrm{rel}}$, $\Delta\phi_{12}$) é:
$$\text{ON} = (1 - f_{\mathrm{DPS}}) \cdot \text{OFF} + f_{\mathrm{DPS}} \cdot \text{MIX}$$

Dois estimadores complementares são calculados em `analysis/dps_template_fit/src/fit_fdps.py`:

1. **Estimador de taxa (`f_sub` / `rate_fit`):** independente da forma dos templates,
   $$f_{\mathrm{sub}} = 1 - \frac{r_{\mathrm{OFF}}}{r_{\mathrm{ON}}}, \quad r = \frac{N_{Z+\text{dijet}}}{N_Z}$$
   Na implementação `rate_fit_joint` (`mk_rate_with_f0`), a fração basal de zero jatos $f_0 = N_{Z+0j}^{\mathrm{ON}} / N_Z^{\mathrm{ON}}$ e sua covariância conjunta com os histogramas são propagadas via jackknife/covariância (com opção `--no-f0-cov` apenas para diagnóstico de regressão; note que $r_{\mathrm{OFF}}/r_{\mathrm{ON}}$ entra apenas em $f_{\mathrm{sub}}$, não em $f_0$).
2. **Estimador de forma (`shape_fit`):** verossimilhança multinomial / $\chi^2$ generalizado com matriz de covariância completa incluindo os erros estatísticos finitos dos templates OFF e MIX.

### 3.2 Testes de Closure

- O teste de closure compara o formato de $(\text{ON} - \text{OFF})$ normalizado com o template $\text{MIX}$.
- Se o closure em um observável apresentar $\chi^2/\mathrm{ndof} \gg 1$ (como ocorre atualmente em $\Delta p_T^{\mathrm{rel}}$ e $\Delta\phi_{12}$ na janela `cz10`), o `shape_fit` desse observável **não deve ser combinado nem citado como medida final** sem investigação da sistemática correspondente.

---

## 4. Propagação de Incertezas na Pocket Formula (`extract_sigma_eff.py`)

Para $\sigma_{\mathrm{eff}} = g(\sigma_B, f_{\mathrm{DPS}}, R) = \frac{R}{f_{\mathrm{DPS}}}\,\sigma_B$ (onde $R = f_0\,\sigma_Z / \sigma_{Z+2j}$, equivalente a $\sigma_{\mathrm{eff}} = f_0\,T / (f_{\mathrm{DPS}}\,r_{\mathrm{ON}})$), a variância é calculada por propagação matricial em `analysis/common/statistics/uncertainties.py` (`pocket_sigma_eff`):
$$\mathrm{Var}(\sigma_{\mathrm{eff}}) = \nabla g^T C \nabla g$$
onde $C$ é a matriz de covariância de $\mathbf{x} = (\sigma_B, f_{\mathrm{DPS}}, R)^T$:
- Inclui $\delta\sigma_B$, $\delta f_{\mathrm{DPS}}$ e $\delta R$ (com $\sum w^2$ e covariância entre $N_Z$ e $N_{Z+\text{dijet}}$ quando disponíveis).
- Permite covariâncias não-nulas entre $f_{\mathrm{DPS}}$ e $R$ caso sejam estimados na mesma amostra (ou assume covariância nula explicitamente documentada quando provenientes de estimadores independentes).

---

## 5. Validação do Event Mixing (`analysis/event_mixing/`)

- A suíte de validação (`val_*.py`) verifica fechamento cinemático do $Z$, ortogonalidade, multiplicidade efetiva de pareamento ($K_{\mathrm{eff}}$, Variance Inflation Factor $\mathrm{VIF}_Z$ e $\mathrm{VIF}_P$) e compatibilidade de distribuições de controle, emitindo `VAL_summary.{txt,json}` com contagens `PASS / WARN / FAIL / INFO`.
