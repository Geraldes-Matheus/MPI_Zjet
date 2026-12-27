#!/usr/bin/env python3
"""
make_file_list_mixing.py
Gera o file_list_mixing.txt usado pelo submit_mixing.sub.

Cada linha:  <Z_PATH>,<DIJET_PATH_1;DIJET_PATH_2;...>

- Coluna separada por VIRGULA (e' o que o "queue ... from file" do Condor
  espera).
- Dentro da 2a coluna, multiplos arquivos dijet sao separados por PONTO
  E VIRGULA, justamente para nao colidir com a virgula usada pelo Condor
  para separar as colunas.

Cada arquivo dijet e' usado em exatamente UMA linha (nunca reaproveitado
entre jobs de mixing diferentes), distribuido em grupos aproximadamente
iguais entre os arquivos Z disponiveis.

Uso:
  python3 make_file_list_mixing.py \
      --z-dir      /eos/cms/store/group/phys_smp/ec/mgeralde/MPI/Data/MC_MPI/Pythia8/mixing/Zonly/off \
      --dijet-dir  /eos/cms/store/group/phys_smp/ec/mgeralde/MPI/Data/MC_MPI/Pythia8/mixing/DijetOnly/off \
      --output     file_list_mixing.txt \
      --seed       42
"""

import argparse
import os
import math
import random
import subprocess


def list_eos_dir(path, use_xrdfs=False, xrdfs_host="eoscms.cern.ch"):
    """Lista arquivos .hepmc.gz num diretorio do EOS.

    Por padrao usa os.listdir (funciona quando o EOS esta montado via FUSE,
    o caso tipico em lxplus/interativo). Se --use-xrdfs for passado, usa
    'xrdfs <host> ls <path>' em vez disso (util rodando de onde o EOS nao
    esta montado via POSIX).
    """
    if use_xrdfs:
        result = subprocess.run(
            ["xrdfs", xrdfs_host, "ls", path],
            capture_output=True, text=True, check=True,
        )
        files = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    else:
        files = [os.path.join(path, f) for f in os.listdir(path)]

    files = [f for f in files if f.endswith(".hepmc.gz")]
    files.sort()
    return files


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--z-dir", required=True,
                     help="Diretorio EOS com os HepMC.gz Z-only (ja dentro do subdir on/off)")
    ap.add_argument("--dijet-dir", required=True,
                     help="Diretorio EOS com os HepMC.gz dijet-only (ja dentro do subdir on/off)")
    ap.add_argument("--output", default="file_list_mixing.txt")
    ap.add_argument("--seed", type=int, default=42,
                     help="Seed para embaralhar a ordem antes de agrupar (reprodutibilidade)")
    ap.add_argument("--use-xrdfs", action="store_true",
                     help="Usa 'xrdfs ls' em vez de os.listdir (EOS nao montado via POSIX)")
    ap.add_argument("--max-dijet-per-line", type=int, default=None,
                     help="Teto opcional de arquivos dijet por linha (None = sem teto)")
    args = ap.parse_args()

    random.seed(args.seed)

    z_files = list_eos_dir(args.z_dir, use_xrdfs=args.use_xrdfs)
    dijet_files = list_eos_dir(args.dijet_dir, use_xrdfs=args.use_xrdfs)

    n_z = len(z_files)
    n_d = len(dijet_files)

    if n_z == 0:
        raise RuntimeError(f"Nenhum arquivo Z-only encontrado em {args.z_dir}")
    if n_d == 0:
        raise RuntimeError(f"Nenhum arquivo dijet-only encontrado em {args.dijet_dir}")

    # Embaralha para nao correlacionar ordem de geracao (seed/processo) com
    # ordem de pareamento.
    random.shuffle(z_files)
    random.shuffle(dijet_files)

    # Quantos arquivos dijet por linha (por arquivo Z), distribuidos o mais
    # igualmente possivel.
    k = math.ceil(n_d / n_z)
    if args.max_dijet_per_line is not None:
        k = min(k, args.max_dijet_per_line)

    print(f"Arquivos Z-only     : {n_z}")
    print(f"Arquivos dijet-only : {n_d}")
    print(f"Dijet por linha (k) : {k}")

    lines = []
    d_cursor = 0
    n_lines_written = 0

    for z_path in z_files:
        if d_cursor >= n_d:
            break  # esgotou os arquivos dijet disponiveis
        chunk = dijet_files[d_cursor: d_cursor + k]
        d_cursor += len(chunk)
        dijet_field = ";".join(chunk)
        lines.append(f"{z_path},{dijet_field}")
        n_lines_written += 1

    n_z_unused = n_z - n_lines_written
    n_d_unused = n_d - d_cursor

    with open(args.output, "w") as fout:
        fout.write("\n".join(lines) + "\n")

    print(f"\nLinhas escritas       : {n_lines_written}")
    print(f"Arquivos Z nao usados : {n_z_unused}"
          + ("  <-- sobrou dijet insuficiente para todos os Z" if n_z_unused else ""))
    print(f"Arquivos dijet nao usados: {n_d_unused}"
          + ("  <-- normal, resto da divisao" if n_d_unused else ""))
    print(f"Saida: {args.output}")


if __name__ == "__main__":
    main()
