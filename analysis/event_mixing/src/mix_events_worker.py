#!/usr/bin/env python3
"""
mix_events_worker.py  (v2)

Event mixing para gerar amostras de DPS (2HS) e TPS (3HS) sinteticas:
  - eventos "Z-only"  (gen_z.cc, MPI off)
  - eventos "jatos"   (gen_j_hardqcd.cc, HardQCD em bins de pTHat, MPI off)

A saida e' um HepMC.gz compativel com ana_zjets_MPIobs_prd_worker.py e
ana_zjets_PRL_worker.py (vertices falsos com status 21 = HS primario do Z e
status 31 = HS secundario de cada parceiro).

PESOS (leia antes de usar)
--------------------------
Arquivos de jato com o MESMO bin de pTHat (pthat_min/pthat_max no sidecar
<arquivo>.xsec.json) sao agrupados: sigma_b = media de sigma_gen ponderada por
N lidos, e cada evento do grupo pesa  w_J = sigma_b / (soma dos N do grupo) [mb].
Assim, varios arquivos do mesmo bin NAO multiplicam a secao de choque.
Sem pthat_min/max no sidecar, cada arquivo vira um grupo proprio.
Bins que se sobrepoem ou mistura de MPI on/off no mesmo job sao erro.
CADA JOB DEVE RECEBER TODOS OS BINS: se faltar um bin, sigma_sel fica errado e
a soma de jobs com bins diferentes nao reconstroi o resultado.
Apos os vetos/prefiltro,
    sigma_sel = soma(w_J dos sobreviventes)   [mb]

COMBINAR JOBS: cada job completo e' um estimador independente de <X> por Z.
Some os numeradores sum(w*X) de todos os jobs e divida pela soma dos
z_weight_sum (nao some medias de jobs com bins faltando).
Cada Z sorteia seus parceiros com probabilidade proporcional a w_J (com
reposicao). Com N parceiros por evento e K eventos misturados por Z:

    w_par = w_Z * sigma_sel**N / N! / K            [mb**N]
    (se --sigma-eff-mb for dado, tambem divide por sigma_eff**N -> adimensional)

Isto assume parceiros independentes com numero medio mu = sigma_sel/sigma_eff
(expansao de Poisson SEM o fator exp(-mu): vale para mu << 1). N=1 e N=2 sao os
termos de ordem mu e mu^2/2; some as duas amostras para ter os dois.

NORMALIZACAO NA ANALISE: <X> por evento Z = soma(w_par * X) / z_weight_sum
(z_weight_sum no sidecar <output>.mix.json). NAO normalize pela soma dos w_par.

sigma_eff e' um fator aplicado no preenchimento (ou nunca, se so interessam
formas). Nao o use para "medir" sigma_eff dessa amostra: ele sai igual ao que
voce colocou, por construcao.

Uso:
  python3 mix_events_worker.py \
      --z-file out_z_off_s1.hepmc.gz \
      --dijet-files j_pt10_20.hepmc.gz j_pt20_40.hepmc.gz j_pt40_inf.hepmc.gz \
      --output mixed_s7.hepmc.gz --seed 7 \
      --partners-per-z 3 --n-partners 1 --z-ptz-max 15
"""

import sys
import os
from pathlib import Path
_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
import json
import math
import argparse
from itertools import islice

import numpy as np
import pyhepmc
import fastjet as fj
from analysis.common.io.hepmc import get_max_abs_weight, read_event_weight
from analysis.common.physics.selections import CHARGED_STABLE_PIDS


def build_arg_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--z-file", required=True, nargs="+")
    ap.add_argument("--dijet-files", required=True, nargs="+")
    ap.add_argument("--output", required=True)
    ap.add_argument("--seed", type=int, required=True)

    # Mixing
    ap.add_argument("--partners-per-z", type=int, default=1,
                    help="K: quantos eventos misturados por evento Z")
    ap.add_argument("--n-partners", type=int, default=1, choices=[1, 2],
                    help="N: parceiros de jato por evento misturado (2 => 3HS)")
    ap.add_argument("--sigma-eff-mb", type=float, default=None,
                    help="se dado, inclui 1/sigma_eff**N no peso (adimensional)")

    # Z (default alinhado ao Template Fit: jatos carregados R=0.5, pT>=20, |eta|<2.0)
    ap.add_argument("--z-mass-lo", type=float, default=50.0)
    ap.add_argument("--z-mass-hi", type=float, default=140.0)
    ap.add_argument("--z-muon-pt-min", type=float, default=15.0)
    ap.add_argument("--z-muon-eta-max", type=float, default=2.5)
    ap.add_argument("--z-ptz-max", type=float, default=None,
                    help="pre-corte em pT(Z) [GeV] para nao gastar parceiros "
                         "com Z que a analise descartaria (ex.: 15)")
    ap.add_argument("--z-jet-veto-mode", choices=["charged", "all"], default="charged",
                    help="particulas usadas no veto de jatos do lado Z (padrao: charged, igual ao fit)")
    ap.add_argument("--z-jet-veto-pt", type=float, default=20.0)
    ap.add_argument("--z-jet-veto-r", type=float, default=0.5)
    ap.add_argument("--z-jet-veto-eta", type=float, default=2.0)
    ap.add_argument("--z-jet-veto-const-eta", type=float, default=float("inf"))

    # Lado jato e sobreposicao muon-jato
    ap.add_argument("--dijet-muon-veto-pt", type=float, default=20.0)
    ap.add_argument("--dijet-min-jet-pt", type=float, default=0.0)
    ap.add_argument("--dijet-min-njets", type=int, default=0)
    ap.add_argument("--dijet-jet-r", type=float, default=0.4)
    ap.add_argument("--muon-jet-dr", type=float, default=0.0,
                    help="se > 0, mede (e opcionalmente veta) jatos do parceiro com dR(mu, jet) < cut")
    ap.add_argument("--veto-muon-jet-overlap", action="store_true",
                    help="se ativo junto com --muon-jet-dr > 0, descarta pares com sobreposicao")

    ap.add_argument("--no-verify", action="store_true")
    return ap

# =============================================================================
# HELPERS (eventos viram arrays numpy (n,5): px, py, pz, E, pid)
# =============================================================================
def read_final(event):
    rows = [(p.momentum.px, p.momentum.py, p.momentum.pz, p.momentum.e, p.pid)
            for p in event.particles if p.status == 1]
    return np.array(rows, dtype=np.float64).reshape(-1, 5)


def event_weight(event):
    try:
        return float(event.weights[0]) if len(event.weights) else 1.0
    except Exception:
        return 1.0


def pt_eta(arr):
    pt = np.hypot(arr[:, 0], arr[:, 1])
    ratio = np.divide(arr[:, 2], pt, out=np.zeros_like(pt), where=pt > 0)
    return pt, np.arcsinh(ratio)


def not_neutrino(arr):
    return ~np.isin(np.abs(arr[:, 4]).astype(int), (12, 14, 16))


def find_loose_z(arr, z_muon_pt_min=15.0, z_muon_eta_max=2.5, z_mass_lo=50.0, z_mass_hi=140.0):
    """Melhor par mu-(pid 13) mu+(pid -13) mais proximo de mZ na janela frouxa.
    Retorna (i_mu_minus, i_mu_plus, pT_Z) ou None."""
    pid = arr[:, 4].astype(int)
    pt, eta = pt_eta(arr)
    ok = (np.abs(pid) == 13) & (pt > z_muon_pt_min) \
         & (np.abs(eta) < z_muon_eta_max)
    best, best_diff = None, 1e18
    for a in np.where(ok & (pid == 13))[0]:
        for b in np.where(ok & (pid == -13))[0]:
            s = arr[a, :4] + arr[b, :4]
            m = math.sqrt(max(s[3] ** 2 - s[0] ** 2 - s[1] ** 2 - s[2] ** 2, 0.0))
            if not (z_mass_lo <= m <= z_mass_hi):
                continue
            d = abs(m - 91.1876)
            if d < best_diff:
                best_diff, best = d, (int(a), int(b), math.hypot(s[0], s[1]))
    return best


def make_pseudojets(arr):
    return [fj.PseudoJet(float(r[0]), float(r[1]), float(r[2]), float(r[3]))
            for r in arr]


def select_jet_veto_particles(arr, drop=(), mode="charged", const_eta_max=float("inf")):
    """Seleciona particulas do lado Z para o veto de jatos (charged ou all)."""
    if mode == "charged":
        pid = np.abs(arr[:, 4]).astype(int)
        keep = np.isin(pid, list(CHARGED_STABLE_PIDS))
        if math.isfinite(const_eta_max):
            _, eta = pt_eta(arr)
            keep &= np.abs(eta) < const_eta_max
    else:
        keep = not_neutrino(arr)
    if drop:
        keep[list(drop)] = False
    return arr[keep]


def z_side_clean_array(arr, drop=(), mode="charged", pt_min=20.0, jet_r=0.5, eta_max=2.0, const_eta_max=float("inf")):
    """Veta se, fora dos 2 muons do Z, houver jato duro conforme a definicao especificada."""
    sub = select_jet_veto_particles(arr, drop=drop, mode=mode, const_eta_max=const_eta_max)
    if len(sub) == 0:
        return True
    cs = fj.ClusterSequence(make_pseudojets(sub), fj.JetDefinition(fj.antikt_algorithm, jet_r))
    jets = cs.inclusive_jets(pt_min)
    return not any(abs(j.eta()) < eta_max and j.pt() >= pt_min for j in jets)


def has_muon_jet_overlap(z_arr, muon_indices, partner_arrs, dr_cut=0.5, jet_r=0.5, pt_min=20.0, eta_max=2.0, mode="charged"):
    """Verifica se algum jato do(s) parceiro(s) sobrepoe um dos muons do Z dentro de dR < dr_cut."""
    if dr_cut <= 0.0:
        return False
    _, eta_z, = pt_eta(z_arr[list(muon_indices)])
    phi_z = np.arctan2(z_arr[list(muon_indices), 1], z_arr[list(muon_indices), 0])
    for parr in partner_arrs:
        sub = select_jet_veto_particles(parr, drop=(), mode=mode)
        if len(sub) == 0:
            continue
        cs = fj.ClusterSequence(make_pseudojets(sub), fj.JetDefinition(fj.antikt_algorithm, jet_r))
        for j in cs.inclusive_jets(pt_min):
            if abs(j.eta()) >= eta_max or j.pt() < pt_min:
                continue
            j_eta = j.eta()
            j_phi = math.atan2(j.py(), j.px())
            for m_eta, m_phi in zip(eta_z, phi_z):
                dphi = (j_phi - m_phi + math.pi) % (2.0 * math.pi) - math.pi
                if math.hypot(j_eta - m_eta, dphi) < dr_cut:
                    return True
    return False


def dijet_side_clean(arr, muon_veto_pt=20.0):
    """Veta se houver muon com pT acima do limiar."""
    pid = np.abs(arr[:, 4]).astype(int)
    pt, _ = pt_eta(arr)
    return not np.any((pid == 13) & (pt > muon_veto_pt))


def dijet_side_prefilter(arr, min_njets=0, min_jet_pt=0.0, jet_r=0.4):
    """Pre-filtro opcional. DEVE ser conservador (limiar bem abaixo do corte de
    analise, ja que a analise usa jatos de particulas carregadas); so remove o
    que nao passaria. A perda e' contabilizada nos pesos (sigma_sel)."""
    if min_njets <= 0:
        return True
    sub = arr[not_neutrino(arr)]
    if len(sub) == 0:
        return False
    cs = fj.ClusterSequence(make_pseudojets(sub),
                            fj.JetDefinition(fj.antikt_algorithm, jet_r))
    return len(cs.inclusive_jets(min_jet_pt)) >= min_njets


def load_xsec(path):
    sc = path + ".xsec.json"
    if not os.path.exists(sc):
        sys.exit(f"ERRO: sidecar ausente ({sc}). O gerador terminou? "
                 f"Sem ele nao ha como normalizar.")
    with open(sc) as fh:
        d = json.load(fh)
    for k in ("sigma_gen_mb", "n_written"):
        if k not in d:
            sys.exit(f"ERRO: chave '{k}' ausente em {sc}")
    return d


def hepmc_particle(row):
    return pyhepmc.GenParticle(
        pyhepmc.FourVector(float(row[0]), float(row[1]), float(row[2]), float(row[3])),
        int(row[4]), 1)


def make_fake_hs_vertex(arr, hs_status, hs_pid):
    """Vertice cujo pai incoming tem o status de HS que o worker do PRL espera
    (21 = primario, 31 = MPI) e cujos filhos sao as particulas finais."""
    tot = arr[:, :4].sum(axis=0)
    vtx = pyhepmc.GenVertex()
    vtx.add_particle_in(pyhepmc.GenParticle(
        pyhepmc.FourVector(float(tot[0]), float(tot[1]), float(tot[2]), float(tot[3])),
        hs_pid, hs_status))
    for row in arr:
        vtx.add_particle_out(hepmc_particle(row))
    return vtx


def build_mixed_event(z_arr, partner_arrs, event_number, weight):
    evt = pyhepmc.GenEvent(pyhepmc.Units.GEV, pyhepmc.Units.MM)
    evt.event_number = event_number
    evt.weights = [weight]
    evt.add_vertex(make_fake_hs_vertex(z_arr, 21, 23))          # HS_IN_PRI
    for parr in partner_arrs:
        evt.add_vertex(make_fake_hs_vertex(parr, 31, 21))       # HS_IN_MPI
    return evt


def main():
    args = build_arg_parser().parse_args()
    if args.partners_per_z < 1:
        sys.exit("ERRO: --partners-per-z deve ser >= 1")

    # =========================================================================
    # PASSO 1: Z-only
    # =========================================================================
    z_events = []   # (array, w_Z, (ia, ib))
    n_z_read = 0
    MAX_ABS_WEIGHT = get_max_abs_weight()
    n_z_weight_spikes = 0
    for zfile in args.z_file:
        print(f"Lendo Z-only: {zfile}")
        with pyhepmc.open(zfile) as f:
            for event in f:
                n_z_read += 1
                w_z, ok = read_event_weight(event, MAX_ABS_WEIGHT)
                if not ok:
                    n_z_weight_spikes += 1
                    continue
                arr = read_final(event)
                res = find_loose_z(
                    arr,
                    z_muon_pt_min=args.z_muon_pt_min,
                    z_muon_eta_max=args.z_muon_eta_max,
                    z_mass_lo=args.z_mass_lo,
                    z_mass_hi=args.z_mass_hi,
                )
                if res is None:
                    continue
                ia, ib, ptz = res
                if args.z_ptz_max is not None and ptz >= args.z_ptz_max:
                    continue
                if not z_side_clean_array(
                    arr,
                    drop=(ia, ib),
                    mode=args.z_jet_veto_mode,
                    pt_min=args.z_jet_veto_pt,
                    jet_r=args.z_jet_veto_r,
                    eta_max=args.z_jet_veto_eta,
                    const_eta_max=args.z_jet_veto_const_eta,
                ):
                    continue
                z_events.append((arr, w_z, (ia, ib)))
    if n_z_weight_spikes > 0:
        print(f"[WARN] Ignorados {n_z_weight_spikes} evento(s) Z-only com |w| > {MAX_ABS_WEIGHT:g} (DECISION-007)")
    print(f"  Z-only: {len(z_events)}/{n_z_read} sobreviventes")
    if not z_events:
        sys.exit("ERRO: nenhum Z sobreviveu.")

    # =========================================================================
    # PASSO 2: eventos jato com peso sigma_gen/N por arquivo
    # =========================================================================
    file_info = []   # um dict por arquivo: path, xs, n_read, kept
    for dfile in args.dijet_files:
        xs = load_xsec(dfile)
        n_read, kept = 0, []
        print(f"Lendo jatos: {dfile}  (sigma_gen = {xs['sigma_gen_mb']:.6g} mb)")
        with pyhepmc.open(dfile) as f:
            for event in f:
                n_read += 1
                arr = read_final(event)
                if dijet_side_clean(arr, muon_veto_pt=args.dijet_muon_veto_pt) and dijet_side_prefilter(
                    arr,
                    min_njets=args.dijet_min_njets,
                    min_jet_pt=args.dijet_min_jet_pt,
                    jet_r=args.dijet_jet_r,
                ):
                    kept.append(arr)
        if n_read == 0:
            sys.exit(f"ERRO: {dfile} vazio")
        if n_read != xs["n_written"]:
            print(f"  AVISO: {n_read} eventos lidos != n_written={xs['n_written']} "
                  f"(arquivo truncado?)")
        if xs.get("n_failed", 0) > 1e-3 * max(xs.get("n_accepted", n_read), 1):
            print(f"  AVISO: n_failed={xs['n_failed']} nao e' desprezivel")
        file_info.append({"path": dfile, "xs": xs, "n_read": n_read, "kept": kept})
        print(f"  {len(kept)}/{n_read} sobreviventes")

    # ---- agrupar por bin de pTHat e calcular o peso por evento --------------
    mpi_vals = {fi["xs"].get("mpi") for fi in file_info if "mpi" in fi["xs"]}
    if len(mpi_vals) > 1:
        sys.exit(f"ERRO: arquivos de jato misturam MPI {sorted(mpi_vals)} no mesmo job")

    groups = {}
    for fi in file_info:
        xs = fi["xs"]
        if "pthat_min" in xs and "pthat_max" in xs:
            key = (float(xs["pthat_min"]), float(xs["pthat_max"]))
        else:
            key = ("arquivo", fi["path"])
        groups.setdefault(key, []).append(fi)

    bins = sorted((k[0], k[1] if k[1] > 0 else float("inf"))
                  for k in groups if k[0] != "arquivo")
    for (lo1, hi1), (lo2, hi2) in zip(bins, bins[1:]):
        if lo2 < hi1:
            sys.exit(f"ERRO: bins de pTHat se sobrepoem: [{lo1},{hi1}) e [{lo2},{hi2}) "
                     f"(dupla contagem da secao de choque)")

    j_arrays, j_weights = [], []
    for key, fis in groups.items():
        n_tot = sum(fi["n_read"] for fi in fis)
        sigma_b = sum(fi["xs"]["sigma_gen_mb"] * fi["n_read"] for fi in fis) / n_tot
        w_evt = sigma_b / n_tot
        for fi in fis:
            j_arrays.extend(fi["kept"])
            j_weights.extend([w_evt] * len(fi["kept"]))
        print(f"Grupo {key}: {len(fis)} arquivo(s), N = {n_tot}, "
              f"sigma_b = {sigma_b:.6g} mb, w_evt = {w_evt:.4g} mb")

    if not j_arrays:
        sys.exit("ERRO: nenhum evento de jato sobreviveu.")

    w_J = np.array(j_weights)
    sigma_sel = float(w_J.sum())
    n_eff_J = float(w_J.sum() ** 2 / (w_J ** 2).sum())
    print(f"sigma_sel = {sigma_sel:.6g} mb ; N_eff dos parceiros = {n_eff_J:.0f} "
          f"de {len(w_J)}")
    if n_eff_J < 100:
        print("AVISO: poucos parceiros efetivos; flutuacoes grandes. "
              "Gere mais jatos nos bins de pTHat que dominam sigma_sel.")
    if args.sigma_eff_mb:
        mu = sigma_sel / args.sigma_eff_mb
        print(f"mu = sigma_sel/sigma_eff = {mu:.4g}")
        if mu > 0.3:
            print("AVISO: mu nao e' << 1; a expansao sem exp(-mu) perde validade.")

    # =========================================================================
    # PASSO 3: sorteio ponderado dos parceiros
    # =========================================================================
    rng = np.random.default_rng(args.seed)
    K, N = args.partners_per_z, args.n_partners
    n_z = len(z_events)
    cum = np.cumsum(w_J / sigma_sel)
    cum[-1] = 1.0
    draws = np.searchsorted(cum, rng.random(size=(n_z * K, N)), side="right")
    draws = np.minimum(draws, len(w_J) - 1)

    pair_factor = sigma_sel ** N / math.factorial(N) / K
    if args.sigma_eff_mb:
        pair_factor /= args.sigma_eff_mb ** N

    # =========================================================================
    # PASSO 4: escrita e checagem de sobreposicao muon-jato
    # =========================================================================
    print(f"Escrevendo {n_z * K} eventos (K={K}, N={N}) em {args.output}")
    z_weight_sum = float(sum(w for _, w, _ in z_events))
    n_out = 0
    n_mu_overlap = 0
    w_mu_overlap = 0.0
    n_candidates = 0
    with pyhepmc.open(args.output, "w") as fout:
        for iz, (zarr, wz, mu_pair) in enumerate(z_events):
            for k in range(K):
                n_candidates += 1
                idx = draws[iz * K + k]
                parrs = [j_arrays[i] for i in idx]
                if args.muon_jet_dr > 0.0 and has_muon_jet_overlap(
                    zarr,
                    mu_pair,
                    parrs,
                    dr_cut=args.muon_jet_dr,
                    jet_r=args.z_jet_veto_r,
                    pt_min=args.z_jet_veto_pt,
                    eta_max=args.z_jet_veto_eta,
                    mode=args.z_jet_veto_mode,
                ):
                    n_mu_overlap += 1
                    w_mu_overlap += wz * pair_factor
                    if args.veto_muon_jet_overlap:
                        continue
                mixed = build_mixed_event(zarr, parrs, n_out, wz * pair_factor)
                fout.write(mixed)
                n_out += 1

    frac_overlap = (n_mu_overlap / n_candidates) if n_candidates > 0 else 0.0
    if args.muon_jet_dr > 0.0:
        print(f"Sobreposicao muon-jato (dR<{args.muon_jet_dr}): {n_mu_overlap}/{n_candidates} ({frac_overlap:.3%})"
              + (" [VETADO]" if args.veto_muon_jet_overlap else " [MEDIDO]"))

    with open(args.output + ".mix.json", "w") as fh:
        json.dump({
            "n_z_events": n_z, "z_weight_sum": z_weight_sum,
            "partners_per_z": K, "n_partners": N,
            "sigma_sel_mb": sigma_sel, "n_eff_partners": n_eff_J,
            "sigma_eff_mb": args.sigma_eff_mb,
            "weight_unit": "dimensionless" if args.sigma_eff_mb else f"mb^{N}",
            "n_output_events": n_out,
            "normalisation": "<X> per Z = sum(w*X)/z_weight_sum",
            "z_jet_veto": {
                "mode": args.z_jet_veto_mode,
                "pt": args.z_jet_veto_pt,
                "r": args.z_jet_veto_r,
                "eta": args.z_jet_veto_eta,
                "const_eta": (args.z_jet_veto_const_eta if math.isfinite(args.z_jet_veto_const_eta) else None),
            },
            "muon_jet_overlap": {
                "dr_cut": args.muon_jet_dr,
                "vetoed": bool(args.veto_muon_jet_overlap),
                "n_overlap": n_mu_overlap,
                "n_candidates": n_candidates,
                "frac_overlap": frac_overlap,
                "weight_overlap": w_mu_overlap,
            },
        }, fh, indent=2)

    if not args.no_verify:
        with pyhepmc.open(args.output) as f:
            head = list(islice(f, 20))
        if not head:
            sys.exit("ERRO: saida ilegivel/vazia na verificacao")
        print(f"Verificacao: {len(head)} primeiros eventos relidos ok")

    print(f"OK: {n_out} eventos misturados; z_weight_sum = {z_weight_sum:g}")


if __name__ == "__main__":
    main()
