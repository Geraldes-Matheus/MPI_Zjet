# Auditoria Técnica Comparativa e Rastreamento de Proveniência

Última atualização: 2026-12-18  
Este documento consolida as **comparações lado a lado** exigidas antes de qualquer unificação de código ou classificação definitiva de campanhas de resultados (Etapas 2–4).

---

## 1. Comparação: Os Dois `sigma_jet_worker.py`

| Critério | `analysis/mix/src/sigma_jet_worker.py` (v2) | `analysis/MC/src/sigma_eff_prl/sigma_jet_worker.py` |
|---|---|---|
| **Papel** | Contagem inclusiva e dijet (exclusiva/inclusiva) para PRD/mix | Contagem inclusiva de jatos para PRL Eq. (5) |
| **Observáveis contados** | `S1` ($\sum n$), `S2` ($\sum n^2$), `E2` ($n\ge 2$), `E2_excl` ($n=2$) | `S1` ($\sum n$), `S2` ($\sum n^2$) |
| **Retorno de `count_file()`** | **5-tupla**: `(S1, S2, E2, E2_excl, nev)` | **3-tupla**: `(S1, S2, nev)` |
| **Grade padrão (`DEFAULT_GRID`)** | 11 pts: `[5, 8, 10, 12, 15, 18, 20, 25, 30, 40, 50]` | 16 pts: `[5, 8, 10, 12, 15, 18, 20, 25, 30, 35, 40, 45, 50, 60, 70, 80]` |
| **Raio do jato (`--jet-r`)** | `0.5` | `0.4` |
| **Corte de rapidez/eta do jato** | `--jet-eta` (default `False` = `|y| < 2.0`); salva `use_eta` | `--jet-rap / --no-jet-rap` (default `True` = `|y| < 2.0`); salva `use_rap` |
| **Cortes de traços** | `--track-pt-min 0.0`, `--track-eta-max None` (salvo como `-1.0`) | `--track-pt-min 0.5`, `--track-eta-max 2.4` |
| **Subtração de área** | Não suportada | `--area-sub` + `--raw-margin 5.0` (importa `jets_area.py`) |
| **Chaves `.npz` salvas** | `S1, S2, E2, E2_excl, n_events, grid, jet_r, jet_y_max, use_eta, track_pt_min, track_eta_max` | `S1, S2, n_events, grid, jet_r, jet_y_max, use_rap, track_pt_min, area_sub, raw_margin, track_eta_max` |

**Recomendação para a Etapa 2:**
- Não fundir os dois workers apagando suas convenções: manter um núcleo compartilhado parametrizado (ex.: em `analysis/common/physics/jets.py`) e preservar a compatibilidade de metadados (`use_rap` / `use_eta`, `area_sub`, `E2`, `E2_excl`).
- Qualquer novo `.npz` de `sigma_jet` deve gravar metadados completos e explícitos para que o extrator nunca precise adivinhar parâmetros por omissão.

---

## 2. Comparação: Os Três `extract_sigma_eff.py`

| Critério | `analysis/mix/src/extract_sigma_eff.py` (v2) | `analysis/MC/src/sigma_eff_prl/extract_sigma_eff.py` (v3) | `analysis/MC/src/fit_prd/extract_sigma_eff.py` (v4) |
|---|---|---|---|
| **Fórmula física** | PRL Eq. (5): $\sigma_{\rm eff} = \sigma_{\rm jet} / \langle n \rangle^{\rm pure\text{-}MPI}$ | PRL Eq. (5): $\sigma_{\rm eff} = \sigma_{\rm jet} / \langle n \rangle^{\rm pure\text{-}MPI}$ | Pocket formula PRD: $\sigma_{\rm eff} = (R / f_{\rm DPS})\,\sigma_B$ |
| **Entrada lado Z** | `merged_onoffmix.npz` (`cz10`, `cz2`) | `merged_sigeff.npz` (qualquer `cz*`, checa `meta_*`) | `merged_v2.npz` (`on__nj_<cut>`) + JSON do `fit_fdps.py` |
| **Entrada lado jato** | `sigma_jet_worker` + HardQCD `.xsec.json` | `sigma_jet_worker` + HardQCD `.xsec.json` | `partial_sjet_*.npz` (`E2_excl` ou fallback `E2`) + `.xsec.json` |
| **Defaults de jato** | `R=0.5`, `track_pt_min=0`, `track_eta_max=None`, `|eta|` no help mas `|y|` no worker | `R=0.4`, `track_pt_min=0.5`, `track_eta_max=2.4`, `--jet-rap`, `--area-sub` | Lê `partial_sjet` de path hardcoded em `analysis/mix/output/partial_sjet` |
| **Bootstrap / Erros** | Bootstrap por job/arquivo (`sigma_eff_boot.py`), exige `--zpartials` | Bootstrap automático dos jobs empilhados no `merged_sigeff.npz` (ou `--zpartials`) | Apenas `dsigma_eff = sigma_eff * (dR / R)` com `dR = R*sqrt(1/N0 + 1/N2)` (sem pesos, sem $\delta f_{\rm DPS}$, sem $\delta \sigma_B$) |
| **Bugs identificados** | 1. `--pt-min-grid` tem default de 15 pts que conflita com `.npz` de 12 pts;<br>2. Sem `--partials`, desempacota 3-tupla mas `mix/sigma_jet_worker.py` retorna 5-tupla e acessa `a.jet_eta` inexistente. | Usa `nw` (`n_written` do sidecar) em vez de `nev` quando `nev != nw` (apenas emite aviso). | 1. Calcula `R` exclusivo (`nj==2`) e $\sigma_B$ exclusivo (`E2_excl`), mas sugere JSON `ge2` (`>=2` jatos);<br>2. `dR` ignora $\sum w^2$;<br>3. Omite $\delta f_{\rm DPS}$, $\delta \sigma_B$ e covariâncias;<br>4. Paths AFS/EOS hardcoded. |

---

## 3. Comparação: Cadeia `analysis/mix/` (v1) vs `analysis/MC/src/fit_prd/` (v2/v3)

### 3.1 Grafo de Dependências
- **Cadeia `analysis/mix/` (v1):**
  `ana_onoffmix_worker.py` $\to$ `ana_onoffmix_merge.py` (`merged_onoffmix.npz`) $\to$
  - `fit_mpi_dps.py` (ajuste 1D em 16 observáveis: $R_{\rm MPI} = A_{\rm fit} T_{\rm DPS}$ com Jacobiano de normalização e `--vif-z`/`--vif-p`)
  - `extract_sigma_eff.py` (v2, Eq. 5)
  - `compare_mpi_dps.py` (**legado com bug**: subtrai duas densidades normalizadas a 1)
- **Cadeia `analysis/MC/src/fit_prd/` (v2/v3):**
  `ana_onoffmix_worker_v2.py` (usa `onoff_common.py`, separa `ge2` e `eq2`, lê `.mix.json`) $\to$ `ana_onoffmix_merge_v2.py` (`merged_v2.npz`, empilha jobs `(J, ...)` e calcula `nz0 = nz / sigma_sel`) $\to$
  - `fit_fdps.py` (`fit_fdps_v3`: 3 estimadores com jackknife entre jobs: `integral`, `rate_fit` GLS, `shape_fit` conjunto + `dpstruth`) $\to$ `fit_v3_results_<cut>_<sel>.json`
  - `extract_sigma_eff.py` (v4, usa `merged_v2.npz` + `fit_v3_results_*.json` + `partial_sjet`)

### 3.2 Diferenças Matemáticas e de Implementação
1. **Parametrização de $f_{\rm DPS}$:**
   - `fit_mpi_dps.py` ajusta a taxa diferencial $R_{\rm MPI}(x) = (r_{\rm on} - r_{\rm off})/\Delta_x$ contra a forma unitária $T_{\rm DPS}(x)$ do `mix` com fator de escala livre $A_{\rm fit}$ (taxa de DPS por $Z$).
   - `fit_fdps.py` modela no espaço por $Z$: $r_{{\rm on}, i} = r_{{\rm sps}, i} + g f_0 T_i$ (onde $g = 1/\sigma_{\rm eff}$, $f_0 = N_{Z+0j}/N_Z$ no ON, $T_i = S_i/N_{Z0j}$ do `mix`), além do `shape_fit` $p_{\rm on} = (1-f)p_{\rm sps} + f p_{\rm mix}$ com vínculo $\sum p = 1$ (removendo 1 bin por observável).
   - **Nota técnica em `fit_fdps.py`:** `rate_fit` trata $f_0$ como exato (sem propagar $\operatorname{Var}(f_0)$ nem $\operatorname{Cov}(f_0, r_{\rm on})$); `plot_all` lê `EDGES` de `onoff_common` em vez de `edge_*` salvo no `.npz`.
2. **Definição de $R$ na *pocket formula*:**
   - Em `fit_prd/extract_sigma_eff.py:56-65`, $R = N_{Z+0j}/N_{Z+2j}$ (exclusivo `==2`), consistente com $f_0 T$ quando usado com `eq2` (`fit_v3_results_all_eq2.json`), mas **inconsistente** se combinado com `ge2` (`fit_v3_results_all_ge2.json`).
   - Em `ana_onoffmix_worker_v2.py`, `jets` usa $|\eta|<2.0$ e `pT >= 20`, enquanto `n_above` (`nja_*`) usa `|y| < 2.0` e `pT > t`.
3. **Bugs confirmados no merge v1 (`analysis/mix/src/ana_onoffmix_merge.py`):**
   - Linhas 964–967 / 1089–1093: multiplica e divide `pure_raw` pela largura de bin deixando `pure_sumw` normalizado a $1/\Delta$ em vez de $1$.

---

## 4. Auditoria de Proveniência dos Resultados Existentes

> **Regra:** Nenhum resultado abaixo é marcado como "validado" ou atribuído definitivamente a PRL/PRD apenas pelo nome do diretório; registramos exatamente o que os arquivos provam e o que falta confirmar.

| Conjunto de Arquivos | Valores Principais Observados | Código Gerador Compatível | O que os arquivos provam | O que NÃO está registrado (A CONFIRMAR) |
|---|---|---|---|---|
| `results/figures/plots_sigma_eff/sigma_eff_summary_{cz2,cz15}.txt`, `sigma_eff_cov_*.txt`, `r152_summary.txt` | `cz2` (plateau 20–50): $34.9242 \pm 0.6189$ mb ($\chi^2/\text{ndf}=6.621/6$);<br>`cz15` (plateau 20–50): $30.9234 \pm 0.1920$ mb ($\chi^2/\text{ndf}=11.85/6$);<br>$r_{15/2}$ (`|y|<2`, GLS 20–60): $1.12589 \pm 0.01988$ ($\chi^2(r=1)=48.72/8$); sem corte de rapidez: $1.11863 \pm 0.01893$ ($\chi^2=49.41/8$). | `sigma_eff_prl/extract_sigma_eff.py` (v3) e `extract_r152.py` | Grade `15..60` GeV (10 pts); $\sigma_{\rm jet}(20)=0.232821$ mb; covariância bootstrap $7\times 7$ gravada. | Commit exato, se `--area-sub` foi `0` ou `1`, `jet_r`, cortes de traços e caminhos exatos do `.npz` usado (verificar `meta_*` no `merged_sigeff.npz` no lxplus). |
| `analysis/mix/plots/sigma_eff_eq5_prl/sigma_eff_summary_{cz2,cz10}.txt`, `sigma_eff_cov_*.txt` | `cz2` (plateau 20–60): $32.7518 \pm 0.4052$ mb ($\chi^2/\text{ndf}=13.03/7$);<br>`cz10` (plateau 20–60): $29.5788 \pm 0.1406$ mb ($\chi^2/\text{ndf}=21/7$). | `analysis/mix/src/extract_sigma_eff.py` (v2) | Grade `15..80` GeV (12 pts); $\sigma_{\rm jet}(20)=0.341312$ mb (maior que `0.232821` mb acima, consistente com cone maior/sem corte de traços); covariância bootstrap $8\times 8$. | Seleção exata do `.npz` de entrada (`merged_onoffmix.npz`), número de jobs e versão exata do `sigma_jet`. |
| `results/figures/sigma_eff_prd/fit_v3_results_all_{ge2,eq2}.json` (cópia `ge2` em `plots_sigma_eff/`) | `ge2` (`dptrel+ds`, `sps=off`):<br>`cz2`: `integral` $22.55 \pm 0.94$ mb ($f=0.911$), `rate_fit` $22.64$ mb ($\chi^2/\text{ndf}=17.0/9$, $p=0.049$), `shape_fit` $f=0.743$ ($\chi^2/\text{ndf}=19.2/17$, $p=0.319$).<br>`cz10`: `rate_fit` $21.45$ mb ($\chi^2/\text{ndf}=239.1/9$, $p=2\times 10^{-46}$), `shape_fit` $f=0.361$ ($\chi^2/\text{ndf}=168.4/17$).<br>`eq2`: `cz2` `rate_fit` $23.08$ mb ($p=0.077$), `cz10` `rate_fit` $21.85$ mb ($\chi^2/\text{ndf}=231.1/9$). | `analysis/MC/src/fit_prd/fit_fdps.py` (`fit_fdps_v3`) | `sel` (`ge2` vs `eq2`), `obs=["dptrel", "ds"]`, `sps="off"`, falha clara de closure do `rate_fit` e `shape_fit` em `cz20/cz10/cz5` vs ajuste aceitável em `cz2`. | Caminho exato do `merged_v2.npz`, número de jobs no jackknife, `git_commit` e valor exato de `T` (do `mix`). |
| `analysis/mix/plots/fit_mpi_dps/fit_mpi_dps_summary.txt` | `ds_cz10`: $\chi^2/\text{ndf}=7.66/9=0.85$ (`fracL1=0.952`); `ds_cz2`: $3.83/9=0.43$; `dptrel_cz2`: $17.0/9=1.89$; tensão em `dptrel_cz10` ($23.0$), `dphijj_cz10` ($15.1$), `ptj1_cz10` ($21.8$). | `analysis/mix/src/fit_mpi_dps.py` (v8) | Uso de `--vif-z`/`--vif-p` e `merged_onoffmix.npz`. | Parâmetros exatos da linha de comando (`vif-z`, `vif-p`), commit e amostra de entrada. |
| `analysis/mix/plots/validation/plots/VAL_summary.{txt,json}` | **PASS 71 \| WARN 8 \| FAIL 0 \| INFO 15**. 2.447.859 eventos `mix` ($N=1, K_{\rm eff}=3.0, {\rm VIF}_Z=3.0, {\rm VIF}_P=1.24$); fechamento de $\sigma_{\rm sel}$ ($+0.03\%$) e $\sigma_{\rm jet}$ ($10\text{–}50$ GeV, todos $\|z\|\le 1.9$). | `analysis/mix/src/val_merge.py` + `val_*_worker.py` | 6 WARNs são por sobreposição na clusterização conjunta em `all`/`ptz45` (passam na clusterização separada e para $p_T^Z \le 15$); 2 WARNs são por baixa estatística em `ptz2` (488 `on`, 49 `off`). | Commit e lista exata de arquivos de entrada na execução. |
| `results/tables/statistics_summary.txt` vs `results/tables/98.txt` | `statistics_summary.txt`: ON $7.773.130$ / OFF $7.981.493$, eff $p_T^Z<10 = 67.75\%$ (ON) / $68.04\%$ (OFF).<br>`98.txt`: ON `sum_w` $2.242\times 10^{10}$ / OFF $2.258\times 10^{10}$, eff $p_T^Z<10 = 48.15\%$ / $48.45\%$. | `analysis/MC/src/prd/stats_prd.py` | Amostra unweighted (~Pythia8 standalone) vs amostra weighted (~POWHEG+Pythia8). | Identificação da amostra exata de cada tabela e commit correspondente. |
