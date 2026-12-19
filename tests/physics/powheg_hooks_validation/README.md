# Validação Isolada de `PowhegHooks` (`POWHEG + Pythia8`)

Este diretório implementa um teste controlado **fora da produção** (`mc_generation/pythia8/src/shower_zjets_prd_sts1_zip.cc` não foi alterado) para responder se a ausência de `PowhegHooks.h` / `setUserHooksPtr(...)` causa excesso de radiação dura ou distorção em $\langle p_T^{j1}\rangle$ vs $p_T^Z$.

## Critérios de Aprovação antes de Alterar a Produção
1. Executar `run_hooks_comparison.sh` em 1–2 arquivos `.lhe` reais (NLO e/ou MiNNLO) com `MPI=off` e mesma seed.
2. Comparar com `mc_generation/validation/check_lhe_zjets.py` (nível LHE) e `analysis/prl_observables/` (nível hadron):
   - Verificar que o matching `hooks=on` (`SpaceShower:pTmaxMatch=2`, `TimeShower:pTmaxMatch=2`) reproduz o espectro esperado de `pT(j1)` em $p_T^Z \to 0$ e na diagonal $p_T^{j1} \approx p_T^Z$.
   - Testar explicitamente `nFinal=1` vs `nFinal=2` (conforme processo `Zj` NLO vs `ZjMiNNLO`) e `MPIveto=0` vs `1` quando `MPI=on`.
3. Só atualizar `shower_zjets_prd_sts1_zip.cc` após registrar os resultados em `DECISIONS.md` e `tests/TEST_REPORT.md`.
