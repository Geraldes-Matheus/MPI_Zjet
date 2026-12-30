#!/usr/bin/env python3
"""
Pre-filtro GEN para eventos MiNNLO+Pythia8 MPI-OFF (template SPS) antes da
simulacao Geant4 (CMSSW 106X), com contabilidade exata dos denominadores
fiduciais Z(->mu+mu-) para calculo de taxas por Z (rate_B e r_{15/2}).
"""

from __future__ import annotations

import argparse
import glob
import gzip
import json
import math
import shutil
import subprocess
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

CUTS_PTZ: tuple[tuple[str, Optional[float]], ...] = (
    ("incl", None),
    ("cz20", 20.0),
    ("cz15", 15.0),
    ("cz10", 10.0),
    ("cz5", 5.0),
    ("cz2", 2.0),
)


def rapidity_from_4vec(px: float, py: float, pz: float, e: float) -> float:
    """Calcula rapidez y = 0.5 * ln((E + pz)/(E - pz)) com protecao numerica."""
    num = e + pz
    den = e - pz
    if num <= 0.0 and den <= 0.0:
        return 0.0
    if den <= 1e-12:
        return 20.0 if pz >= 0.0 else -20.0
    if num <= 1e-12:
        return -20.0 if pz <= 0.0 else 20.0
    return 0.5 * math.log(num / den)


def eta_from_3vec(px: float, py: float, pz: float) -> float:
    """Calcula pseudorapidez eta com protecao para pT -> 0."""
    pt = math.hypot(px, py)
    if pt <= 1e-12:
        if pz > 0.0:
            return 20.0
        if pz < 0.0:
            return -20.0
        return 0.0
    return math.asinh(pz / pt)


def select_dimuon(
    muons: Sequence[tuple[float, int, Any, float, float, float, float]],
    pt_min: float,
    eta_max: float,
    use_rapidity: bool,
    m_lo: float,
    m_hi: float,
) -> Optional[dict[str, Any]]:
    """
    Seleciona o par de muons de maior pT com carga oposta dentro dos cortes.

    Cada item de `muons` e `(pt, pid, part_id, px, py, pz, e)`.
    """
    cands = []
    for mu in muons:
        pt, pid, part_id, px, py, pz, e = mu
        if pt <= pt_min:
            continue
        ang = abs(rapidity_from_4vec(px, py, pz, e)) if use_rapidity else abs(eta_from_3vec(px, py, pz))
        if ang < eta_max:
            cands.append(mu)

    if len(cands) < 2:
        return None

    cands.sort(key=lambda item: item[0], reverse=True)
    m1, m2 = cands[0], cands[1]
    if m1[1] * m2[1] >= 0:
        return None

    px = m1[3] + m2[3]
    py = m1[4] + m2[4]
    pz = m1[5] + m2[5]
    e = m1[6] + m2[6]
    m2_inv = e * e - (px * px + py * py + pz * pz)
    m_ll = math.sqrt(max(0.0, m2_inv))
    if not (m_lo <= m_ll <= m_hi):
        return None

    return {
        "m_ll": m_ll,
        "pt_z": math.hypot(px, py),
        "mu1_id": m1[2],
        "mu2_id": m2[2],
    }


def evaluate_event_for_sps_filter(
    weight: float,
    muons: Sequence[tuple[float, int, Any, float, float, float, float]],
    jets: Sequence[tuple[float, float]],
    ptz_max: float = 25.0,
    jet_pt_min: float = 13.0,
    jet_y_max: float = 2.4,
    njet_min: int = 1,
    mu_pt_min: float = 20.0,
    mu_eta_max: float = 2.6,
    mll_lo: float = 55.0,
    mll_hi: float = 125.0,
    max_weight: float = 1e7,
) -> dict[str, Any]:
    """
    Avalia simultaneamente:
      1) Denominadores fiduciais GEN Z (pT_mu > 25, |y_mu| < 2.4, 60 <= M_ll <= 120)
         e multiplicidade de jatos fiduciais (pT > 20, |y| < 2.0) por corte pT_Z;
      2) Criterio frouxo do pre-filtro SPS para passagem ao Geant4.

    `jets` e uma sequencia de `(pt, y)` de jatos AK4 ja sem os 2 muons do Z.
    """
    if not math.isfinite(weight) or abs(weight) >= max_weight:
        return {"bad_weight": True, "pass_filter": False}

    z_fid = select_dimuon(
        muons,
        pt_min=25.0,
        eta_max=2.4,
        use_rapidity=True,
        m_lo=60.0,
        m_hi=120.0,
    )
    z_loose = select_dimuon(
        muons,
        pt_min=mu_pt_min,
        eta_max=mu_eta_max,
        use_rapidity=False,
        m_lo=mll_lo,
        m_hi=mll_hi,
    )

    n_jets_fid20 = sum(1 for jpt, jy in jets if jpt > 20.0 and abs(jy) < 2.0)
    n_jets_loose = sum(1 for jpt, jy in jets if jpt > jet_pt_min and abs(jy) < jet_y_max)

    pass_filter = False
    if z_loose is not None:
        pass_ptz = True if ptz_max <= 0.0 else (z_loose["pt_z"] < ptz_max)
        pass_filter = pass_ptz and (n_jets_loose >= njet_min)

    fid_cuts = {}
    for cut_name, cut_val in CUTS_PTZ:
        in_cut = z_fid is not None and (cut_val is None or z_fid["pt_z"] < cut_val)
        fid_cuts[cut_name] = in_cut

    return {
        "bad_weight": False,
        "weight": float(weight),
        "pass_filter": pass_filter,
        "z_fid": z_fid,
        "z_loose": z_loose,
        "n_jets_fid20": n_jets_fid20,
        "n_jets_loose": n_jets_loose,
        "fid_cuts": fid_cuts,
    }


class PrefilterStats:
    """Acumulador de estatisticas e denominadores fiduciais do pre-filtro SPS."""

    def __init__(self) -> None:
        self.n_read = 0
        self.n_bad_weight = 0
        self.n_neg_weight = 0
        self.sum_w_all = 0.0
        self.sum_w2_all = 0.0
        self.n_passed = 0
        self.sum_w_passed = 0.0
        self.sum_w2_passed = 0.0
        self.fid_by_cut: dict[str, dict[str, float]] = {
            name: {
                "n_gen_z_fid": 0,
                "sum_w_gen_z_fid": 0.0,
                "sum_w2_gen_z_fid": 0.0,
                "sum_w_gen_z_fid_ge1j20": 0.0,
                "sum_w_gen_z_fid_eq2j20": 0.0,
                "sum_w_gen_z_fid_ge2j20": 0.0,
            }
            for name, _ in CUTS_PTZ
        }

    def update(self, eval_res: dict[str, Any]) -> None:
        self.n_read += 1
        if eval_res.get("bad_weight", False):
            self.n_bad_weight += 1
            return

        w = float(eval_res["weight"])
        w2 = w * w
        if w < 0.0:
            self.n_neg_weight += 1
        self.sum_w_all += w
        self.sum_w2_all += w2

        if eval_res["pass_filter"]:
            self.n_passed += 1
            self.sum_w_passed += w
            self.sum_w2_passed += w2

        nj20 = int(eval_res["n_jets_fid20"])
        for cut_name, in_cut in eval_res["fid_cuts"].items():
            if not in_cut:
                continue
            slot = self.fid_by_cut[cut_name]
            slot["n_gen_z_fid"] += 1
            slot["sum_w_gen_z_fid"] += w
            slot["sum_w2_gen_z_fid"] += w2
            if nj20 >= 1:
                slot["sum_w_gen_z_fid_ge1j20"] += w
            if nj20 == 2:
                slot["sum_w_gen_z_fid_eq2j20"] += w
            if nj20 >= 2:
                slot["sum_w_gen_z_fid_ge2j20"] += w

    def to_dict(self) -> dict[str, Any]:
        n_valid = self.n_read - self.n_bad_weight
        eff_unw = (self.n_passed / n_valid) if n_valid > 0 else 0.0
        eff_w = (self.sum_w_passed / self.sum_w_all) if self.sum_w_all != 0.0 else 0.0
        return {
            "n_read": self.n_read,
            "n_bad_weight": self.n_bad_weight,
            "n_valid": n_valid,
            "n_neg_weight": self.n_neg_weight,
            "sum_w_all": self.sum_w_all,
            "sum_w2_all": self.sum_w2_all,
            "n_passed": self.n_passed,
            "sum_w_passed": self.sum_w_passed,
            "sum_w2_passed": self.sum_w2_passed,
            "filter_eff_unweighted": eff_unw,
            "filter_eff_weighted": eff_w,
            "fid_by_cut": self.fid_by_cut,
        }


def _resolve_inputs(patterns: Iterable[str]) -> list[Path]:
    resolved: list[Path] = []
    for raw in patterns:
        matches = sorted(glob.glob(raw))
        if matches:
            resolved.extend(Path(m) for m in matches)
        else:
            p = Path(raw)
            if p.exists():
                resolved.append(p)
            else:
                raise FileNotFoundError(f"Arquivo de entrada nao encontrado: {raw}")
    if not resolved:
        raise FileNotFoundError("Nenhum arquivo HepMC de entrada encontrado.")
    return resolved


def filter_hepmc_files(
    input_paths: Sequence[str | Path],
    out_hepmc: str | Path,
    out_meta: str | Path,
    ptz_max: float = 25.0,
    jet_pt_min: float = 13.0,
    jet_y_max: float = 2.4,
    njet_min: int = 1,
    mu_pt_min: float = 20.0,
    mu_eta_max: float = 2.6,
    mll_lo: float = 55.0,
    mll_hi: float = 125.0,
    max_weight: float = 1e7,
    max_passed: int = 0,
    max_read: int = 0,
) -> dict[str, Any]:
    """Le arquivos HepMC (.hepmc ou .hepmc.gz), aplica pre-filtro SPS e grava HepMC2 + JSON."""
    import fastjet as fj
    import pyhepmc

    out_hepmc_path = Path(out_hepmc)
    out_meta_path = Path(out_meta)
    out_hepmc_path.parent.mkdir(parents=True, exist_ok=True)
    out_meta_path.parent.mkdir(parents=True, exist_ok=True)

    is_gz = out_hepmc_path.suffix == ".gz"
    raw_hepmc_path = out_hepmc_path.with_suffix("") if is_gz else out_hepmc_path

    jdef = fj.JetDefinition(fj.antikt_algorithm, 0.4)
    cluster_pt_min = min(float(jet_pt_min), 10.0)
    stats = PrefilterStats()
    stop_early = False

    with pyhepmc.io.WriterAsciiHepMC2(str(raw_hepmc_path)) as writer:
        for fp in input_paths:
            if stop_early:
                break
            with pyhepmc.open(str(fp)) as reader:
                for ev in reader:
                    if max_read > 0 and stats.n_read >= max_read:
                        stop_early = True
                        break

                    w = float(ev.weights[0]) if len(ev.weights) > 0 else 1.0
                    muons = []
                    vis = []
                    for p in ev.particles:
                        if p.status != 1:
                            continue
                        apid = abs(p.pid)
                        mom = p.momentum
                        pt = math.hypot(mom.px, mom.py)
                        if apid == 13:
                            muons.append((pt, p.pid, p.id, mom.px, mom.py, mom.pz, mom.e))
                        if apid not in (12, 14, 16):
                            vis.append((p.id, fj.PseudoJet(mom.px, mom.py, mom.pz, mom.e)))

                    # Remove os 2 muons candidatos do Z (prioriza selecao frouxa, senao fiducial)
                    z_ref = select_dimuon(
                        muons,
                        pt_min=mu_pt_min,
                        eta_max=mu_eta_max,
                        use_rapidity=False,
                        m_lo=mll_lo,
                        m_hi=mll_hi,
                    )
                    if z_ref is None:
                        z_ref = select_dimuon(
                            muons,
                            pt_min=25.0,
                            eta_max=2.4,
                            use_rapidity=True,
                            m_lo=60.0,
                            m_hi=120.0,
                        )
                    exclude_ids = {z_ref["mu1_id"], z_ref["mu2_id"]} if z_ref is not None else set()
                    pj_list = [pj for pid_part, pj in vis if pid_part not in exclude_ids]

                    cs = fj.ClusterSequence(pj_list, jdef)
                    jets = [(j.pt(), j.rap()) for j in cs.inclusive_jets(cluster_pt_min)]

                    eval_res = evaluate_event_for_sps_filter(
                        weight=w,
                        muons=muons,
                        jets=jets,
                        ptz_max=ptz_max,
                        jet_pt_min=jet_pt_min,
                        jet_y_max=jet_y_max,
                        njet_min=njet_min,
                        mu_pt_min=mu_pt_min,
                        mu_eta_max=mu_eta_max,
                        mll_lo=mll_lo,
                        mll_hi=mll_hi,
                        max_weight=max_weight,
                    )
                    stats.update(eval_res)

                    if eval_res["pass_filter"]:
                        writer.write_event(ev)
                        if max_passed > 0 and stats.n_passed >= max_passed:
                            stop_early = True
                            break

    if is_gz:
        with open(raw_hepmc_path, "rb") as fin, gzip.open(out_hepmc_path, "wb", compresslevel=6) as fout:
            shutil.copyfileobj(fin, fout)
        raw_hepmc_path.unlink(missing_ok=True)

    payload = {
        "inputs": [str(p) for p in input_paths],
        "out_hepmc": str(out_hepmc_path),
        "cuts": {
            "ptz_max": ptz_max,
            "jet_pt_min": jet_pt_min,
            "jet_y_max": jet_y_max,
            "njet_min": njet_min,
            "mu_pt_min": mu_pt_min,
            "mu_eta_max": mu_eta_max,
            "mll_lo": mll_lo,
            "mll_hi": mll_hi,
            "max_weight": max_weight,
            "max_passed": max_passed,
            "max_read": max_read,
        },
        "stats": stats.to_dict(),
    }
    out_meta_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def _stage_in_file(src_path: str, dst_dir: Path) -> Path:
    """Copia arquivo local ou de EOS para `dst_dir` usando xrdcp quando necessario."""
    if src_path.startswith("root://"):
        dst = dst_dir / Path(src_path).name
        subprocess.run(["xrdcp", "-f", src_path, str(dst)], check=True)
        return dst
    if src_path.startswith("/eos/cms/"):
        dst = dst_dir / Path(src_path).name
        subprocess.run(["xrdcp", "-f", f"root://eoscms.cern.ch/{src_path}", str(dst)], check=True)
        return dst
    if src_path.startswith("/eos/user/"):
        dst = dst_dir / Path(src_path).name
        subprocess.run(["xrdcp", "-f", f"root://eosuser.cern.ch/{src_path}", str(dst)], check=True)
        return dst
    return Path(src_path)


def _stage_out_file(local_path: Path, remote_path: str) -> None:
    """Envia `local_path` para caminho exato local ou EOS."""
    remote_dir = str(Path(remote_path).parent).replace("\\", "/")
    if remote_path.startswith("/eos/cms/"):
        subprocess.run(["eos", "root://eoscms.cern.ch", "mkdir", "-p", remote_dir], check=False)
        subprocess.run(["xrdcp", "-f", str(local_path), f"root://eoscms.cern.ch/{remote_path}"], check=True)
    elif remote_path.startswith("/eos/user/"):
        subprocess.run(["eos", "root://eosuser.cern.ch", "mkdir", "-p", remote_dir], check=False)
        subprocess.run(["xrdcp", "-f", str(local_path), f"root://eosuser.cern.ch/{remote_path}"], check=True)
    elif remote_path.startswith("root://"):
        subprocess.run(["xrdcp", "-f", str(local_path), remote_path], check=True)
    else:
        dst = Path(remote_path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(local_path, dst)


def run_batch_json(
    batch_json_path: str | Path,
    scratch_dir: str | Path,
    ptz_max: float = 25.0,
    jet_pt_min: float = 13.0,
    jet_y_max: float = 2.4,
    mu_pt_min: float = 20.0,
    mu_eta_max: float = 2.6,
    mll_lo: float = 55.0,
    mll_hi: float = 125.0,
    max_weight: float = 1e7,
) -> list[dict[str, Any]]:
    """Processa uma lista JSON de chunks (prefiltro em lote para HTCondor)."""
    chunks = json.loads(Path(batch_json_path).read_text(encoding="utf-8"))
    scratch = Path(scratch_dir)
    scratch.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []

    for idx, ch in enumerate(chunks):
        chunk_dir = scratch / f"chunk_{idx:03d}_job{int(ch['job_id']):04d}"
        chunk_dir.mkdir(parents=True, exist_ok=True)
        local_inputs: list[Path] = []
        downloaded: list[Path] = []
        try:
            for inp in ch["inputs"]:
                lp = _stage_in_file(inp, chunk_dir)
                local_inputs.append(lp)
                if lp.parent == chunk_dir:
                    downloaded.append(lp)

            local_hepmc = chunk_dir / Path(ch["out_hepmc_eos"]).name
            local_meta = chunk_dir / Path(ch["out_meta_eos"]).name
            payload = filter_hepmc_files(
                input_paths=local_inputs,
                out_hepmc=local_hepmc,
                out_meta=local_meta,
                ptz_max=ptz_max,
                jet_pt_min=jet_pt_min,
                jet_y_max=jet_y_max,
                njet_min=int(ch["njet_min"]),
                mu_pt_min=mu_pt_min,
                mu_eta_max=mu_eta_max,
                mll_lo=mll_lo,
                mll_hi=mll_hi,
                max_weight=max_weight,
            )
            _stage_out_file(local_hepmc, ch["out_hepmc_eos"])
            _stage_out_file(local_meta, ch["out_meta_eos"])
            results.append(payload["stats"])
            st = payload["stats"]
            print(
                f"[batch chunk {idx + 1}/{len(chunks)} job={ch['job_id']} stream={ch['stream']}] "
                f"lidos={st['n_read']} aprovados={st['n_passed']} ({100.0 * st['filter_eff_unweighted']:.3f}%)"
            )
        finally:
            for p in downloaded:
                p.unlink(missing_ok=True)
            shutil.rmtree(chunk_dir, ignore_errors=True)
    return results


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Pre-filtro GEN SPS (MPI-OFF) para CMSSW FullSim.")
    parser.add_argument("--inputs", nargs="+", default=None, help="Arquivos ou globs HepMC (.hepmc / .hepmc.gz)")
    parser.add_argument("--out-hepmc", default=None, help="Saida HepMC2 (.hepmc ou .hepmc.gz)")
    parser.add_argument("--out-meta", default=None, help="Saida JSON com contadores e denominadores fiduciais")
    parser.add_argument("--batch-json", default=None, help="JSON de lote com multiplos chunks para HTCondor")
    parser.add_argument("--scratch-dir", default="/tmp/sps_prefilter_scratch", help="Diretorio temporario para --batch-json")
    parser.add_argument("--ptz-max", type=float, default=25.0, help="Corte superior em pT_Z [GeV] (<=0 desativa)")
    parser.add_argument("--jet-pt-min", type=float, default=13.0, help="pT minimo do jato no pre-filtro [GeV]")
    parser.add_argument("--jet-y-max", type=float, default=2.4, help="|y| maximo do jato no pre-filtro")
    parser.add_argument("--njet-min", type=int, default=1, help="Numero minimo de jatos no pre-filtro")
    parser.add_argument("--mu-pt-min", type=float, default=20.0, help="pT minimo dos muons no pre-filtro [GeV]")
    parser.add_argument("--mu-eta-max", type=float, default=2.6, help="|eta| maximo dos muons no pre-filtro")
    parser.add_argument("--mll-lo", type=float, default=55.0, help="Limite inferior M_mumu no pre-filtro [GeV]")
    parser.add_argument("--mll-hi", type=float, default=125.0, help="Limite superior M_mumu no pre-filtro [GeV]")
    parser.add_argument("--max-weight", type=float, default=1e7, help="Guarda |w| < max_weight (DECISION-007)")
    parser.add_argument("--max-passed", type=int, default=0, help="Parar apos N eventos aprovados (0=sem limite)")
    parser.add_argument("--max-read", type=int, default=0, help="Parar apos N eventos lidos (0=sem limite)")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _parse_args(argv)
    if args.batch_json:
        run_batch_json(
            batch_json_path=args.batch_json,
            scratch_dir=args.scratch_dir,
            ptz_max=args.ptz_max,
            jet_pt_min=args.jet_pt_min,
            jet_y_max=args.jet_y_max,
            mu_pt_min=args.mu_pt_min,
            mu_eta_max=args.mu_eta_max,
            mll_lo=args.mll_lo,
            mll_hi=args.mll_hi,
            max_weight=args.max_weight,
        )
        return 0
    if not args.inputs or not args.out_hepmc or not args.out_meta:
        raise SystemExit("ERRO: informe --batch-json OU (--inputs, --out-hepmc, --out-meta).")
    input_paths = _resolve_inputs(args.inputs)
    payload = filter_hepmc_files(
        input_paths=input_paths,
        out_hepmc=args.out_hepmc,
        out_meta=args.out_meta,
        ptz_max=args.ptz_max,
        jet_pt_min=args.jet_pt_min,
        jet_y_max=args.jet_y_max,
        njet_min=args.njet_min,
        mu_pt_min=args.mu_pt_min,
        mu_eta_max=args.mu_eta_max,
        mll_lo=args.mll_lo,
        mll_hi=args.mll_hi,
        max_weight=args.max_weight,
        max_passed=args.max_passed,
        max_read=args.max_read,
    )
    st = payload["stats"]
    print(
        f"SPS prefilter concluido: lidos={st['n_read']} (bad_w={st['n_bad_weight']}), "
        f"aprovados={st['n_passed']} (eff={100.0 * st['filter_eff_unweighted']:.3f}%), "
        f"sum_w_all={st['sum_w_all']:.6g}, sum_w_passed={st['sum_w_passed']:.6g}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
