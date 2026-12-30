#!/usr/bin/env python3
"""
Prepara os manifestos, lotes do pre-filtro GEN e listas de tarefas HTCondor
para a producao FullSim MPI-OFF (template SPS, Pacote 2: 20M sps_2j + 1.2M sps_1j),
alem de agregar os JSONs de denominadores fiduciais apos o pre-filtro.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path
from typing import Any, Optional, Sequence

_P_IDX_RE = re.compile(r"_p(\d+)\.hepmc(?:\.gz)?$")
_JOB_ID_RE = re.compile(r"job(\d+)\.(?:root|meta\.json)$")


def filter_metas_matching_miniaod(
    meta_paths: Sequence[str | Path],
    miniaod_paths: Sequence[str | Path],
) -> tuple[list[Path], list[int]]:
    """Filtra `.meta.json` mantendo apenas os job_ids presentes em `miniaod_paths`."""
    present_ids: set[int] = set()
    for mp in miniaod_paths:
        m = _JOB_ID_RE.search(Path(mp).name)
        if m:
            present_ids.add(int(m.group(1)))

    matched: list[Path] = []
    matched_ids: list[int] = []
    for meta in sorted(meta_paths, key=lambda p: str(p)):
        m = _JOB_ID_RE.search(Path(meta).name)
        if m and int(m.group(1)) in present_ids:
            matched.append(Path(meta))
            matched_ids.append(int(m.group(1)))
    return matched, sorted(matched_ids)


def sort_hepmc_files(files: Sequence[str | Path]) -> list[str]:
    """Ordena arquivos HepMC numericamente pelo sufixo `_p<N>.hepmc(.gz)`."""
    def _key(item: str | Path) -> tuple[int, int, str]:
        s = str(item)
        m = _P_IDX_RE.search(s)
        if m:
            return (0, int(m.group(1)), s)
        return (1, 0, s)

    return [str(p) for p in sorted(files, key=_key)]


def build_sps_production_plan(
    hepmc_files: Sequence[str | Path],
    out_eos_base: str,
    n_files_2j: int = 1000,
    files_per_chunk_2j: int = 2,
    n_files_1j: int = 60,
    files_per_chunk_1j: int = 1,
    prefilter_chunks_per_batch: int = 10,
) -> dict[str, Any]:
    """Monta os chunks disjuntos para `sps_2j` (njet>=2) e `sps_1j` (njet>=1)."""
    if n_files_2j < 0 or n_files_1j < 0:
        raise ValueError("n_files_2j e n_files_1j devem ser >= 0.")
    if files_per_chunk_2j <= 0 or files_per_chunk_1j <= 0 or prefilter_chunks_per_batch <= 0:
        raise ValueError("Tamanhos de chunk/batch devem ser > 0.")
    if n_files_2j % files_per_chunk_2j != 0:
        raise ValueError(f"n_files_2j ({n_files_2j}) nao divisivel por files_per_chunk_2j ({files_per_chunk_2j}).")
    if n_files_1j % files_per_chunk_1j != 0:
        raise ValueError(f"n_files_1j ({n_files_1j}) nao divisivel por files_per_chunk_1j ({files_per_chunk_1j}).")

    sorted_files = sort_hepmc_files(hepmc_files)
    needed = n_files_2j + n_files_1j
    if len(sorted_files) < needed:
        raise ValueError(f"Arquivos insuficientes: {len(sorted_files)} < {needed} ({n_files_2j} + {n_files_1j}).")

    base_clean = out_eos_base.rstrip("/")
    files_2j = sorted_files[:n_files_2j]
    files_1j = sorted_files[n_files_2j:needed]
    if not set(files_2j).isdisjoint(set(files_1j)):
        raise AssertionError("Sobreposicao detectada entre arquivos de sps_2j e sps_1j.")

    def _make_chunks(
        file_slice: Sequence[str],
        stream: str,
        njet_min: int,
        files_per_chunk: int,
        job_id_offset: int,
    ) -> list[dict[str, Any]]:
        out_filtered_dir = f"{base_clean}/filtered/{stream}"
        out_miniaod_dir = f"{base_clean}/miniaod/{stream}"
        chunks: list[dict[str, Any]] = []
        n_chunks = len(file_slice) // files_per_chunk
        for k in range(n_chunks):
            job_id = job_id_offset + k
            inp = list(file_slice[k * files_per_chunk : (k + 1) * files_per_chunk])
            stem = f"filtered_{stream}_job{job_id:04d}"
            chunks.append(
                {
                    "job_id": job_id,
                    "stream": stream,
                    "njet_min": njet_min,
                    "inputs": inp,
                    "out_filtered_dir_eos": out_filtered_dir,
                    "out_miniaod_dir_eos": out_miniaod_dir,
                    "out_hepmc_eos": f"{out_filtered_dir}/{stem}.hepmc.gz",
                    "out_meta_eos": f"{out_filtered_dir}/{stem}.meta.json",
                }
            )
        return chunks

    chunks_2j = _make_chunks(files_2j, "sps_2j", njet_min=2, files_per_chunk=files_per_chunk_2j, job_id_offset=0)
    chunks_1j = _make_chunks(files_1j, "sps_1j", njet_min=1, files_per_chunk=files_per_chunk_1j, job_id_offset=1000)
    chunks_all = chunks_2j + chunks_1j

    prefilter_batches = [
        chunks_all[i : i + prefilter_chunks_per_batch]
        for i in range(0, len(chunks_all), prefilter_chunks_per_batch)
    ]

    manifest = {
        "out_eos_base": base_clean,
        "n_files_available": len(sorted_files),
        "n_files_2j": n_files_2j,
        "files_per_chunk_2j": files_per_chunk_2j,
        "n_chunks_2j": len(chunks_2j),
        "n_files_1j": n_files_1j,
        "files_per_chunk_1j": files_per_chunk_1j,
        "n_chunks_1j": len(chunks_1j),
        "n_chunks_total": len(chunks_all),
        "prefilter_chunks_per_batch": prefilter_chunks_per_batch,
        "n_prefilter_batches": len(prefilter_batches),
    }
    return {
        "manifest": manifest,
        "chunks_2j": chunks_2j,
        "chunks_1j": chunks_1j,
        "chunks_all": chunks_all,
        "prefilter_batches": prefilter_batches,
    }


def aggregate_prefilter_metas(meta_paths: Sequence[str | Path]) -> dict[str, Any]:
    """Agrega todos os `.meta.json` de um stream somando denominadores fiduciais exatos."""
    if not meta_paths:
        raise ValueError("Lista de meta_paths vazia para agregacao.")

    scalar_keys = (
        "n_read",
        "n_bad_weight",
        "n_valid",
        "n_neg_weight",
        "sum_w_all",
        "sum_w2_all",
        "n_passed",
        "sum_w_passed",
        "sum_w2_passed",
    )
    totals: dict[str, Any] = {k: 0 if k.startswith("n_") else 0.0 for k in scalar_keys}
    totals["n_meta_files"] = len(meta_paths)
    totals["fid_by_cut"] = {}

    for mp in meta_paths:
        data = json.loads(Path(mp).read_text(encoding="utf-8"))
        st = data["stats"]
        for k in scalar_keys:
            totals[k] += st[k]
        for cut_name, slot in st["fid_by_cut"].items():
            if cut_name not in totals["fid_by_cut"]:
                totals["fid_by_cut"][cut_name] = {
                    fk: 0 if fk.startswith("n_") else 0.0 for fk in slot.keys()
                }
            dst = totals["fid_by_cut"][cut_name]
            for fk, fv in slot.items():
                dst[fk] += fv

    totals["filter_eff_unweighted"] = (
        totals["n_passed"] / totals["n_valid"] if totals["n_valid"] > 0 else 0.0
    )
    totals["filter_eff_weighted"] = (
        totals["sum_w_passed"] / totals["sum_w_all"] if totals["sum_w_all"] != 0.0 else 0.0
    )
    return totals


def write_production_files(
    plan: dict[str, Any],
    out_lists_dir: Path,
    pu_eos_dir: Optional[str] = None,
    pu_file_list: Optional[str] = None,
) -> dict[str, Path]:
    """Grava manifestos, JSONs de lote e listas HTCondor em `out_lists_dir`."""
    out_lists_dir = out_lists_dir.resolve()
    batches_dir = out_lists_dir / "batches"
    batches_dir.mkdir(parents=True, exist_ok=True)

    batch_lines = []
    for b_idx, batch in enumerate(plan["prefilter_batches"]):
        b_name = f"prefilter_batch_{b_idx:03d}.json"
        b_path = batches_dir / b_name
        b_path.write_text(json.dumps(batch, indent=2) + "\n", encoding="utf-8")
        batch_lines.append(f"{b_idx:03d}, {b_path}, {b_name}")

    batch_list_path = out_lists_dir / "prefilter_batch_list.txt"
    batch_list_path.write_text("\n".join(batch_lines) + "\n", encoding="utf-8")

    def _write_task_list(path: Path, chunks: Sequence[dict[str, Any]]) -> None:
        lines = [f"{ch['job_id']}, {ch['stream']}, {ch['out_hepmc_eos']}" for ch in chunks]
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    t2j = out_lists_dir / "fullsim_tasks_sps_2j.txt"
    t1j = out_lists_dir / "fullsim_tasks_sps_1j.txt"
    tall = out_lists_dir / "fullsim_tasks_all.txt"
    _write_task_list(t2j, plan["chunks_2j"])
    _write_task_list(t1j, plan["chunks_1j"])
    _write_task_list(tall, plan["chunks_all"])

    manifest_path = out_lists_dir / "production_manifest.json"
    manifest_path.write_text(json.dumps(plan["manifest"], indent=2) + "\n", encoding="utf-8")

    pu_out = out_lists_dir / "pu_cern_eos.txt"
    if pu_file_list:
        shutil.copy2(pu_file_list, pu_out)
    elif pu_eos_dir and Path(pu_eos_dir).is_dir():
        pu_files = sorted(str(p) for p in Path(pu_eos_dir).glob("*/*.root"))
        pu_out.write_text("\n".join(pu_files) + ("\n" if pu_files else ""), encoding="utf-8")

    return {
        "batch_list": batch_list_path,
        "tasks_2j": t2j,
        "tasks_1j": t1j,
        "tasks_all": tall,
        "manifest": manifest_path,
        "pu_list": pu_out,
    }


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepara producao em lote SPS FullSim ou agrega .meta.json.")
    parser.add_argument("--hepmc-dir", default=None, help="Diretorio com arquivos .hepmc.gz MPI-OFF")
    parser.add_argument("--out-eos-base", default=None, help="Base EOS para filtered/ e miniaod/")
    parser.add_argument("--out-lists-dir", default=None, help="Diretorio de saida para listas e manifestos")
    parser.add_argument("--n-files-2j", type=int, default=1000, help="Total de arquivos para sps_2j (default 1000 = 20M)")
    parser.add_argument("--files-per-chunk-2j", type=int, default=2, help="Arquivos por job sps_2j (default 2)")
    parser.add_argument("--n-files-1j", type=int, default=60, help="Total de arquivos para sps_1j (default 60 = 1.2M)")
    parser.add_argument("--files-per-chunk-1j", type=int, default=1, help="Arquivos por job sps_1j (default 1)")
    parser.add_argument("--prefilter-chunks-per-batch", type=int, default=10, help="Chunks por job de pre-filtro (default 10)")
    parser.add_argument(
        "--pu-eos-dir",
        default="/eos/cms/store/mc/RunIISummer20UL17SIM/MinBias_TuneCP5_13TeV-pythia8/GEN-SIM/106X_mc2017_realistic_v6-v2",
        help="Diretorio local EOS CERN com arquivos MinBias GEN-SIM",
    )
    parser.add_argument("--pu-file-list", default=None, help="Lista existente de arquivos PU (copia para out-lists-dir)")
    parser.add_argument("--aggregate-meta-dir", default=None, help="Modo agregacao: diretorio com *.meta.json")
    parser.add_argument("--match-miniaod-dir", default=None, help="Opcional: casa .meta.json 1-para-1 com MINIAODSIM_UL17_sps_job*.root")
    parser.add_argument("--out-json", default=None, help="Modo agregacao: caminho do JSON consolidado de saida")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _parse_args(argv)
    if args.aggregate_meta_dir:
        if not args.out_json:
            raise SystemExit("ERRO: --out-json e obrigatorio com --aggregate-meta-dir.")
        metas = sorted(Path(args.aggregate_meta_dir).glob("*.meta.json"))
        matched_ids: Optional[list[int]] = None
        if args.match_miniaod_dir:
            miniaods = sorted(Path(args.match_miniaod_dir).glob("MINIAODSIM_UL17_sps_job*.root"))
            metas, matched_ids = filter_metas_matching_miniaod(metas, miniaods)
        totals = aggregate_prefilter_metas(metas)
        if matched_ids is not None:
            totals["matched_job_ids_count"] = len(matched_ids)
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(totals, indent=2) + "\n", encoding="utf-8")
        print(
            f"Agregados {totals['n_meta_files']} meta JSONs: n_read={totals['n_read']}, "
            f"n_passed={totals['n_passed']} ({100.0 * totals['filter_eff_unweighted']:.3f}%)"
        )
        return 0

    if not args.hepmc_dir or not args.out_eos_base or not args.out_lists_dir:
        raise SystemExit("ERRO: informe --hepmc-dir, --out-eos-base e --out-lists-dir.")
    hepmc_files = [str(p) for p in Path(args.hepmc_dir).glob("*.hepmc.gz")]
    if not hepmc_files:
        hepmc_files = [str(p) for p in Path(args.hepmc_dir).glob("*.hepmc")]
    plan = build_sps_production_plan(
        hepmc_files=hepmc_files,
        out_eos_base=args.out_eos_base,
        n_files_2j=args.n_files_2j,
        files_per_chunk_2j=args.files_per_chunk_2j,
        n_files_1j=args.n_files_1j,
        files_per_chunk_1j=args.files_per_chunk_1j,
        prefilter_chunks_per_batch=args.prefilter_chunks_per_batch,
    )
    paths = write_production_files(
        plan=plan,
        out_lists_dir=Path(args.out_lists_dir),
        pu_eos_dir=args.pu_eos_dir,
        pu_file_list=args.pu_file_list,
    )
    m = plan["manifest"]
    print(
        f"Producao SPS preparada: sps_2j={m['n_chunks_2j']} chunks ({m['n_files_2j']} arq), "
        f"sps_1j={m['n_chunks_1j']} chunks ({m['n_files_1j']} arq), "
        f"prefilter_batches={m['n_prefilter_batches']} -> {paths['manifest']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
