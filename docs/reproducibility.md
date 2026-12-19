# Reprodutibilidade e Gestão de Campanhas

Este documento define o padrão de reprodutibilidade para garantir que qualquer número, tabela ou figura usada na dissertação ou nota interna possa ser rastreada até o código, seleção e amostras que a produziram.

---

## 1. Estrutura de `results/campaigns/`

Cada conjunto coerente de resultados é armazenado em `results/campaigns/campaign_XXX/` com a seguinte organização:

```text
results/campaigns/campaign_001/
├── metadata.json
├── figures/
├── tables/
└── summaries/
```

---

## 2. Schema de `metadata.json`

Todo `metadata.json` deve registrar explicitamente (sem preencher valores desconhecidos por suposição — usar `null` ou `"A CONFIRMAR"` quando não verificado nos arquivos locais):

```json
{
  "campaign_id": "campaign_001",
  "status": "produced",
  "git_commit": null,
  "analysis": "sigma_eff_eq5_prl",
  "selection": {
    "jet_radius": 0.4,
    "jet_pt_min": null,
    "jet_rapidity_max": 2.0,
    "muon_pt_min": null,
    "mll_window": null
  },
  "method": {
    "name": "GLS_bootstrap",
    "plateau_range": [20, 50],
    "multiplicity_definition": "inclusive_jets"
  },
  "inputs": [],
  "outputs": [],
  "validation": {
    "closure": "pending",
    "systematics": "pending"
  }
}
```

### Níveis de `status`

1. **`preliminary`**: estudo exploratório inicial.
2. **`produced`**: resultado gerado e salvo com metadados parciais ou completos.
3. **`reproduced`**: re-executado independentemente com o pipeline migrado no lxplus.
4. **`validated`**: aprovado nos testes unitários, de integração, físicos e de closure aplicáveis.
5. **`thesis_approved`**: validado e congelado para citação direta na dissertação.

> [!IMPORTANT]
> Um resultado `produced` ou `reproduced` **não é automaticamente** `validated`.

---

## 3. Seeds e Determinismo

- **Bootstrap / Jackknife:** registrar seed e número de blocos/jobs no resumo de saída.
- **CMSSW GEN:** utilizar `cmssw_simulation/step0_GEN_seeded_cfg.py`, que deriva a seed deterministicamente do `job_id` e grava o par `{job_id, initial_seed, configuration}` para auditoria.

---

## 4. Registros de Controle do Projeto

- [`CHANGELOG.md`](../UPDATES.txt) / `UPDATES.txt`: histórico cronológico (`[update001]`, `[update002]`, ...) do que foi alterado e onde.
- [`PROJECT_STATUS.md`](../PROJECT_STATUS.md): retrato atual do estado de cada pipeline e conjunto de resultados.
- [`DECISIONS.md`](../DECISIONS.md): decisões técnicas e científicas permanentes (ex.: `DECISION-001` sobre consistência `eq2`/`ge2`).
- [`CONTEXT.txt`](../CONTEXT.txt): resumo compacto contínuo para preservação de contexto.
