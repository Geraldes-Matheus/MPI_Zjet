#!/usr/bin/env python3
"""
patch_worker_njets_above.py <ana_onoffmix_worker.py>

Acrescenta ao worker on/off/mix a contagem CUMULATIVA de jatos por limiar de pT
(necessaria para a Eq. 5 do PRL):  njets_above_{incl,cz10,cz2}_{sumw,sumw2}  e  bins_njets_above.

 - o clustering passa a ir ate min(JET_PT_MIN, menor limiar); os jatos da ANALISE continuam
   sendo os de pT >= JET_PT_MIN (nada muda nos outros histogramas);
 - grade: variavel de ambiente NJ_ABOVE_GRID (default "15 18 20 25 30 35 40");
 - sumw += w*n ; sumw2 += w^2*n^2 por evento.
Faz backup em <arquivo>.bak_njabove e para se alguma ancora nao for encontrada exatamente 1 vez.
"""
import sys, shutil
fn = sys.argv[1]
s = open(fn).read()

def sub(old, new):
    global s
    n = s.count(old)
    if n != 1:
        sys.exit(f"ERRO: ancora encontrada {n}x (esperado 1): {old!r}")
    s = s.replace(old, new, 1)

sub("CZ_CUT_2 = 2.0\n", '''CZ_CUT_2 = 2.0

# --- contagem cumulativa de jatos por limiar (Eq. 5 do PRL) ---
NJ_ABOVE_GRID = np.array(
    [float(x) for x in os.environ.get("NJ_ABOVE_GRID", "15 18 20 25 30 35 40").split()]
)
NJA = {
    k: {"sumw": np.zeros(len(NJ_ABOVE_GRID)), "sumw2": np.zeros(len(NJ_ABOVE_GRID))}
    for k in ("incl", "cz10", "cz2")
}
''')
sub("                        ptmin=JET_PT_MIN\n", "                        ptmin=min(JET_PT_MIN, NJ_ABOVE_GRID.min())\n")
sub("        njets = len(jets)\n", '''        # jatos (|eta|<JET_ETA_MAX) com pT acima de cada limiar -- ANTES do corte de analise
        _n_above = np.array(
            [sum(1 for j in jets if j.pt() > t) for t in NJ_ABOVE_GRID],
            dtype=float,
        )
        for _k, _ok in (("incl", True), ("cz10", in_cz10), ("cz2", in_cz2)):
            if _ok:
                NJA[_k]["sumw"] += w * _n_above
                NJA[_k]["sumw2"] += (w * w) * _n_above ** 2
        # a analise continua usando so jatos com pT >= JET_PT_MIN
        jets = [j for j in jets if j.pt() >= JET_PT_MIN]
        njets = len(jets)
''')
sub("np.savez(\n", '''save_dict["bins_njets_above"] = NJ_ABOVE_GRID
for _k in ("incl", "cz10", "cz2"):
    save_dict[f"njets_above_{_k}_sumw"] = NJA[_k]["sumw"]
    save_dict[f"njets_above_{_k}_sumw2"] = NJA[_k]["sumw2"]

np.savez(
''')
shutil.copy(fn, fn + ".bak_njabove")
open(fn, "w").write(s)
print(f"OK: {fn} atualizado (backup em {fn}.bak_njabove)")
