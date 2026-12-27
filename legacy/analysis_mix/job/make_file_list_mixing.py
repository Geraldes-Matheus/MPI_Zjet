#!/usr/bin/env python3
"""
make_file_list_mixing.py  (v3: agrupa os jatos por bin de pTHat automaticamente)
Gera o file_list_mixing.txt usado pelo submit_mixing.sub.

Cada linha:  <Z_PATH>,<DIJET_1;DIJET_2;...>

IMPORTANTE: cada job de mixing precisa receber TODOS os bins de pTHat dos jatos
(o mixer calcula sigma_sel com os arquivos que recebe). Por isso cada linha traz
--files-per-bin arquivo(s) de CADA bin. Um arquivo dijet nunca e' reaproveitado
entre linhas (jobs estatisticamente independentes). O numero de linhas e'
limitado pelo bin com menos arquivos.

Os jatos podem estar numa pasta unica (todos os bins misturados) ou em varias:
o bin de cada arquivo e' lido de <arquivo>.xsec.json (pthat_min/pthat_max) quando
o EOS esta montado, ou do trecho 'pthat<MIN>_<MAX>' do nome do arquivo (usado
tambem com --use-xrdfs). pthat_max <= pthat_min significa "sem limite superior".
Arquivos .hepmc.gz SEM sidecar .xsec.json sao ignorados (job de geracao
incompleto: o mixer abortaria nele).

Uso:
  python3 make_file_list_mixing.py \
      --z-dir      /eos/.../mixing/Zonly/off \
      --dijet-dirs /eos/.../mixing/HardQCD \
      --files-per-bin 1 --output file_list_mixing.txt --seed 42
"""

import argparse
import json
import os
import random
import re
import subprocess
from collections import defaultdict

NAME_RE = re.compile(r"pthat(-?\d+(?:\.\d+)?)_(-?\d+(?:\.\d+)?)")


def list_all(path, use_xrdfs=False, xrdfs_host="eoscms.cern.ch"):
    """Lista todas as entradas de um diretorio (os.listdir, ou 'xrdfs ls')."""
    if use_xrdfs:
        res = subprocess.run(["xrdfs", xrdfs_host, "ls", path],
                             capture_output=True, text=True, check=True)
        return [l.strip() for l in res.stdout.splitlines() if l.strip()]
    return [os.path.join(path, f) for f in os.listdir(path)]


def norm_bin(lo, hi):
    lo, hi = float(lo), float(hi)
    return (lo, -1.0 if hi <= lo else hi)


def bin_of(path, use_xrdfs=False):
    """Retorna ((lo, hi), origem) ou (None, None)."""
    if not use_xrdfs:
        try:
            with open(path + ".xsec.json") as fh:
                d = json.load(fh)
            return norm_bin(d["pthat_min"], d["pthat_max"]), "sidecar"
        except Exception:
            pass
    m = NAME_RE.search(os.path.basename(path))
    if m:
        return norm_bin(m.group(1), m.group(2)), "nome"
    return None, None


def fmt_bin(b):
    return f"{b[0]:g}-{'inf' if b[1] < 0 else format(b[1], 'g')}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--z-dir", required=True)
    ap.add_argument("--dijet-dirs", required=True, nargs="+",
                    help="um ou mais diretorios com os jatos (bins podem estar misturados)")
    ap.add_argument("--files-per-bin", type=int, default=1,
                    help="arquivos de cada bin por job (default 1)")
    ap.add_argument("--output", default="file_list_mixing.txt")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--use-xrdfs", action="store_true")
    args = ap.parse_args()

    random.seed(args.seed)
    fpb = args.files_per_bin
    if fpb < 1:
        raise SystemExit("ERRO: --files-per-bin deve ser >= 1")

    # --- Z ---
    z_files = sorted(f for f in list_all(args.z_dir, args.use_xrdfs)
                     if f.endswith(".hepmc.gz"))
    if not z_files:
        raise SystemExit(f"ERRO: nenhum Z-only em {args.z_dir}")
    random.shuffle(z_files)

    # --- jatos: ler tudo, exigir sidecar, agrupar por bin ---
    entries = []
    for d in args.dijet_dirs:
        entries.extend(list_all(d, args.use_xrdfs))
    sidecars = {e for e in entries if e.endswith(".hepmc.gz.xsec.json")}
    hepmc = sorted(e for e in entries if e.endswith(".hepmc.gz"))

    no_sidecar = [f for f in hepmc if f + ".xsec.json" not in sidecars]
    if no_sidecar:
        print(f"AVISO: {len(no_sidecar)} arquivo(s) sem sidecar .xsec.json ignorados "
              f"(geracao incompleta?), ex.: {os.path.basename(no_sidecar[0])}")
    hepmc = [f for f in hepmc if f + ".xsec.json" in sidecars]

    groups, origins, unknown = defaultdict(list), defaultdict(set), []
    for f in hepmc:
        b, src = bin_of(f, args.use_xrdfs)
        if b is None:
            unknown.append(f)
        else:
            groups[b].append(f)
            origins[b].add(src)
    if unknown:
        raise SystemExit(f"ERRO: {len(unknown)} arquivo(s) sem bin identificavel "
                         f"(sidecar ilegivel e sem 'pthat<MIN>_<MAX>' no nome), "
                         f"ex.: {unknown[0]}")
    if not groups:
        raise SystemExit("ERRO: nenhum arquivo de jato valido")

    # bins que se sobrepoem fariam dupla contagem de sigma_sel
    ordered = sorted(groups)
    for (lo1, hi1), (lo2, hi2) in zip(ordered, ordered[1:]):
        if hi1 < 0 or lo2 < hi1:
            raise SystemExit(f"ERRO: bins de pTHat se sobrepoem: "
                             f"{fmt_bin((lo1, hi1))} e {fmt_bin((lo2, hi2))}")

    for b in ordered:
        random.shuffle(groups[b])

    n_lines = min([len(z_files)] + [len(groups[b]) // fpb for b in ordered])
    if n_lines == 0:
        raise SystemExit("ERRO: algum bin tem menos de --files-per-bin arquivos")

    lines = []
    for i in range(n_lines):
        chosen = []
        for b in ordered:
            chosen.extend(groups[b][i * fpb:(i + 1) * fpb])
        lines.append(f"{z_files[i]},{';'.join(chosen)}")

    with open(args.output, "w") as fout:
        fout.write("\n".join(lines) + "\n")

    print(f"Arquivos Z-only : {len(z_files)}  (usados: {n_lines})")
    for b in ordered:
        n = len(groups[b])
        print(f"Bin pTHat {fmt_bin(b):>10s}: {n:4d} arquivos "
              f"(usados: {n_lines * fpb}, sobram {n - n_lines * fpb})  "
              f"[bin lido do {'/'.join(sorted(origins[b]))}]")
    limiting = [fmt_bin(b) for b in ordered if len(groups[b]) // fpb == n_lines]
    print(f"Linhas escritas : {n_lines}  ({len(ordered) * fpb} arquivos de jato por job)")
    print(f"Limitam o numero de linhas: Z={len(z_files) == n_lines}, "
          f"bins={limiting}")
    print(f"Saida: {args.output}")


if __name__ == "__main__":
    main()