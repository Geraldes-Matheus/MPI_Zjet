#!/usr/bin/env python3
"""
extract_sigma_eff.py  (v3)

sigma_eff pela Eq. (5) de Andersen, Monni, Rottoli, Salam, Soto-Ontoso,
PRL 132, 041901 (2024):

    <n(ptj,min)>^{pure-MPI}_{C_Z} = (1/sigma_eff) * int_{ptj,min} dptj dsigma_jet/dptj

NAO ha ajuste de template: e' uma razao direta de duas quantidades contadas.
  lado Z   : <n>_pure-MPI = (jatos acima de ptj,min por Z)_ON - (idem)_OFF, com ptZ < C_Z
  lado jato: sigma_jet(ptj>ptj,min) = secao de choque INCLUSIVA de jatos (sem Z),
             cada jato contado (nao cada evento), mesma definicao de jato do lado Z.
  sigma_eff(ptj,min) = sigma_jet(ptj > ptj,min) / <n>_pure-MPI(ptj,min)

Correcoes da v2 em relacao a v1:
  * arquivos do MESMO bin de pTHat sao agrupados (sigma_b = media ponderada por N,
    w = sigma_b / sum N). Na v1 cada arquivo entrava com w = sigma_gen/N proprio, e
    a secao de choque do bin era contada tantas vezes quantos arquivos o bin tinha.
  * variancia de sigma_jet com sum w^2 n^2 (e nao n): vários jatos no mesmo evento
    sao correlacionados.
  * opcoes de aceitancia de tracos (--track-pt-min, --track-eta-max) e rapidez do jato,
    para casar exatamente com o worker do lado Z.
  * checagem de cobertura do pTHat minimo e do tamanho da grade vs. o npz.

Mudancas da v3:
  * aceita qualquer janela do merge v2 (--z-cz-cut cz2 | cz15 | ...): a chave e' lida do npz.
  * padroes alinhados com ana_sigma_eff_worker.py v2 / PRL: R=0.4, |y|<2 (--no-jet-rap p/ |eta|),
    tracos pT>0.5 e |eta|<2.4.
  * checa os cortes do lado Z (meta_* gravados pelo merge v2) contra os do lado sigma_jet: aborta se diferirem
    (--ignore-meta desliga). Um partial de sigma_jet sem 'use_rap' e' tratado como |eta| (versao antiga).
  * bootstrap: usa os jobs empilhados do merge v2 automaticamente; --zpartials continua valendo
    (prefixo --zprefix, padrao partial_sigeff_; para o pipeline antigo: partial_onoffmix_).
  * r_15/2 (Eq. 6) esta em extract_r152.py (nao precisa de sigma_jet).

Uso:
    python3 extract_sigma_eff.py <merged_sigeff.npz> <hardqcd_dir> <outdir> [opcoes]
"""
import sys, os, glob, json, argparse
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sigma_jet_worker import count_file, partial_name
import sigma_eff_boot as sb

ap = argparse.ArgumentParser()
ap.add_argument("merged")
ap.add_argument("jet_dir", help="diretorio com .hepmc.gz + .xsec.json (HardQCD por pTHat, ou minimum bias)")
ap.add_argument("outdir")
ap.add_argument("--pt-min-grid", type=float, nargs="+", default=None,
                help="opcional: por padrao usa a grade gravada no npz (bins_njets_above); se dada, tem que ser igual")
ap.add_argument("--jet-r", type=float, default=0.4)
ap.add_argument("--jet-y-max", type=float, default=2.0, help="corte no jato (|y| ou |eta|, veja --jet-rap)")
ap.add_argument("--jet-rap", action=argparse.BooleanOptionalAction, default=True,
                help="--jet-rap: |y| (padrao, PRL); --no-jet-rap: |eta|")
ap.add_argument("--track-pt-min", type=float, default=0.5, help="corte de pT dos tracos (GeV); casar com o lado Z")
ap.add_argument("--track-eta-max", type=float, default=2.4, help="|eta| maximo dos tracos; casar com o lado Z")
ap.add_argument("--z-cz-cut", default="cz2", help="janela de pT_Z: cz2, cz15 (merge v2) ou cz10 (pipeline antigo)")
ap.add_argument("--fit-pt-range", type=float, nargs=2, default=[10., 50.],
                help="faixa de ptj,min para a media do plateau")
ap.add_argument("--area-sub", action="store_true", help="partials/contagem com subtracao de area (igual ao lado Z)")
ap.add_argument("--raw-margin", type=float, default=5.0)
ap.add_argument("--max-files", type=int, default=0, help="debug: limita arquivos")
ap.add_argument("--partials", default=None,
                help="diretorio com partial_sjet_*.npz do sigma_jet_worker.py (Condor). Se dado, nao le HepMC.")
ap.add_argument("--zpartials", default=None,
                help="diretorio com os partials do lado Z. Opcional com o merge v2 (os jobs ja estao no npz)")
ap.add_argument("--zprefix", default="partial_sigeff_", help="prefixo dos partials do lado Z")
ap.add_argument("--ignore-meta", action="store_true", help="nao abortar se os cortes Z e sigma_jet diferirem")
ap.add_argument("--nboot", type=int, default=2000)
ap.add_argument("--seed", type=int, default=1)
args = ap.parse_args()
os.makedirs(args.outdir, exist_ok=True)

# =============================================================================
# 1) LADO Z
# =============================================================================
print(f"Lendo: {args.merged}")
data = np.load(args.merged)
if "bins_njets_above" in data.files:
    grid = np.asarray(data["bins_njets_above"], float)
    if args.pt_min_grid is not None and not (len(args.pt_min_grid) == len(grid) and np.allclose(args.pt_min_grid, grid)):
        sys.exit(f"ERRO: --pt-min-grid {args.pt_min_grid} difere da grade do npz {grid.tolist()}")
elif args.pt_min_grid is not None:
    grid = np.array(args.pt_min_grid, float)
    print("[AVISO] npz sem bins_njets_above: confiando em --pt-min-grid")
else:
    sys.exit("ERRO: npz sem bins_njets_above e sem --pt-min-grid")
n_thr = len(grid)
args.pt_min_grid = grid.tolist()
print(f"Grade de limiares: {grid.tolist()}")
cz = args.z_cz_cut
TEM = -1.0 if args.track_eta_max is None else args.track_eta_max
MINE = dict(jet_r=args.jet_r, jet_y_max=args.jet_y_max, use_rap=float(args.jet_rap),
            track_pt_min=args.track_pt_min, track_eta_max=TEM, area_sub=float(args.area_sub))
metas = {k[5:]: float(np.asarray(data[k]).ravel()[0]) for k in data.files if k.startswith("meta_")}
if metas:
    bad = {k: (metas[k], v) for k, v in MINE.items() if k in metas and not np.isclose(metas[k], v)}
    if bad:
        msg = "lado Z (merge) vs lado sigma_jet (argumentos): " + ", ".join(f"{k}: Z={a:g} jato={b:g}" for k, (a, b) in bad.items())
        if args.ignore_meta: print("[AVISO] cortes diferentes -- " + msg)
        else: sys.exit("ERRO: cortes diferentes entre os dois lados da Eq. 5 -- " + msg + "\n  (use --ignore-meta so se for de proposito)")
    else:
        print("Cortes do lado Z (meta_*) == cortes do lado sigma_jet: OK")
else:
    print("[AVISO] merge sem meta_*: nao da para conferir os cortes do lado Z (merge/worker antigos)")

def get(k):
    return np.asarray(data[k], dtype=float)

on_sw, off_sw = get(f"on_njets_above_{cz}_sumw"), get(f"off_njets_above_{cz}_sumw")
on_sw2, off_sw2 = get(f"on_njets_above_{cz}_sumw2"), get(f"off_njets_above_{cz}_sumw2")
on_nz = float(get(f"on_ptz_{cz}_norm").ravel()[0]); off_nz = float(get(f"off_ptz_{cz}_norm").ravel()[0])
if len(on_sw) != n_thr:
    sys.exit(f"ERRO: o npz tem {len(on_sw)} limiares e --pt-min-grid tem {n_thr}. Use a grade do worker.")
n_pure = on_sw / on_nz - off_sw / off_nz
e_n_pure = np.sqrt(on_sw2 / on_nz**2 + off_sw2 / off_nz**2)

# =============================================================================
# 2) LADO JATO: sigma_jet inclusivo, agrupando arquivos por bin
# =============================================================================
files = sorted(glob.glob(os.path.join(args.jet_dir, "*.hepmc.gz")))
if args.max_files: files = files[:args.max_files]
if not files:
    sys.exit(f"ERRO: nenhum .hepmc.gz em {args.jet_dir}")

groups = defaultdict(list)
for fp in files:
    sc = fp + ".xsec.json"
    if not os.path.exists(sc):
        print(f"  [SKIP] sem sidecar: {os.path.basename(fp)}"); continue
    xs = json.load(open(sc))
    key = (xs.get("pthat_min"), xs.get("pthat_max"), xs.get("mpi"))
    groups[key].append((fp, float(xs["sigma_gen_mb"]), int(xs["n_written"])))
if not groups:
    sys.exit("ERRO: nenhum arquivo com sidecar")
mpis = {k[2] for k in groups}
if len(mpis) > 1:
    sys.exit(f"ERRO: amostras com MPI misturado nos sidecars: {mpis}")
print(f"MPI do jet sample: {mpis}")

sig_above = np.zeros(n_thr); var_above = np.zeros(n_thr)
jet_groups = []
contrib = {}                       # contribuicao de cada bin a cada limiar
for key in sorted(groups, key=lambda k: (k[0] is None, k[0] if k[0] is not None else 0)):
    items = groups[key]
    N = sum(n for _, _, n in items)
    sig_b = sum(n * s for _, s, n in items) / N
    w = sig_b / N
    S1 = np.zeros(n_thr); S2 = np.zeros(n_thr); Sf = []; Nf = []
    for fp, _, nw in items:
        if args.partials:
            pf = os.path.join(args.partials, partial_name(fp))
            if not os.path.exists(pf):
                sys.exit(f"ERRO: falta o parcial {pf}")
            d = np.load(pf)
            if len(d["grid"]) != n_thr or not np.allclose(d["grid"], grid):
                sys.exit(f"ERRO: grade do parcial {pf} difere de --pt-min-grid")
            for nm, mine in MINE.items():
                got = float(d[nm]) if nm in d.files else (0.0 if nm == "use_rap" else None)   # sem use_rap = versao antiga (|eta|)
                if got is not None and not np.isclose(got, mine):
                    sys.exit(f"ERRO: {nm} do parcial ({got}) != argumento ({mine}) em {pf}")
            a1, a2, nev = d["S1"], d["S2"], int(d["n_events"])
            if nev != nw:
                print(f"  [AVISO] {os.path.basename(fp)}: parcial leu {nev} eventos, sidecar diz n_written={nw}")
        else:
            a1, a2, nev = count_file(fp, args)
        S1 += a1; S2 += a2; Sf.append(np.asarray(a1, float)); Nf.append(float(nw))
    sig_above += w * S1; var_above += w**2 * S2
    jet_groups.append(dict(sigma_b=sig_b, S1=np.array(Sf), N=np.array(Nf)))
    contrib[key] = w * S1
    print(f"  bin pTHat[{key[0]},{key[1]}]: {len(items)} arq, N={N}, sigma_b={sig_b:.4g} mb, w={w:.3g} mb/ev")
e_sig = np.sqrt(var_above)

# cobertura: fracao do primeiro bin em cada limiar
first = min((k for k in contrib if k[0] is not None), default=None, key=lambda k: k[0])
if first is not None:
    print(f"\nCobertura (bin mais baixo pTHat>={first[0]}): fracao dele em sigma_jet(>ptj,min)")
    for i, t in enumerate(grid):
        fr = contrib[first][i] / sig_above[i] if sig_above[i] > 0 else np.nan
        flag = "  <-- ALTO: pode faltar contribuicao de pTHat menor" if fr > 0.05 else ""
        print(f"   ptj,min={t:5.1f}: {fr:6.1%}{flag}")

# =============================================================================
# 3) sigma_eff
# =============================================================================
ok = (n_pure > 0) & (e_n_pure > 0) & (sig_above > 0)
seff = np.full(n_thr, np.nan); e_seff = np.full(n_thr, np.nan)
seff[ok] = sig_above[ok] / n_pure[ok]
e_seff[ok] = seff[ok] * np.sqrt((e_sig[ok] / sig_above[ok])**2 + (e_n_pure[ok] / n_pure[ok])**2)

print(f"\n=== sigma_eff(ptj,min)   (ptZ < {cz}) ===")
print(f"  {'ptj,min':>8s} {'sig_jet[mb]':>12s} {'<n>_pure':>12s} {'sigma_eff[mb]':>14s} {'err':>9s}")
for i, t in enumerate(grid):
    if ok[i]:
        print(f"  {t:8.1f} {sig_above[i]:12.4g} {n_pure[i]:12.4g} {seff[i]:14.4g} {e_seff[i]:9.3g}")
    else:
        print(f"  {t:8.1f} {sig_above[i]:12.4g} {n_pure[i]:12.4g} {'N/A':>14s}")

lo, hi = args.fit_pt_range
m = ok & (grid >= lo) & (grid <= hi)
sig_mean = e_sig_mean = np.nan
e_plot = e_seff.copy(); chi2_const = None; Cfull = None
jobs_on = jobs_off = None
if args.zpartials:
    jobs_on = sb.load_z_partials(args.zpartials, "on", cz, grid, prefix=args.zprefix)
    jobs_off = sb.load_z_partials(args.zpartials, "off", cz, grid, prefix=args.zprefix)
else:
    jobs_on, jobs_off = sb.load_z_jobs_npz(data, "on", cz), sb.load_z_jobs_npz(data, "off", cz)
    if jobs_on is not None and jobs_off is not None:
        print("\n(jobs do lado Z lidos do proprio npz do merge v2)")
    else:
        jobs_on = jobs_off = None
if jobs_on is not None:
    print("\n--- Bootstrap por job/arquivo (covariancia completa entre limiares) ---")
    (Son, Non), (Soff, Noff) = jobs_on, jobs_off
    print(f"  jobs ON: {len(Non)}  jobs OFF: {len(Noff)}  | bins de pTHat: {len(jet_groups)}  | B={args.nboot}")
    sj_chk, npure_chk = sb.point_estimate(Son, Non, Soff, Noff, jet_groups)
    print(f"  checagem vs. merged: max|dn_pure/n_pure| = {np.nanmax(np.abs(npure_chk / n_pure - 1)):.2e}, "
          f"max|dsig_jet/sig_jet| = {np.nanmax(np.abs(sj_chk / sig_above - 1)):.2e}  (devem ser ~0)")
    xs = sb.bootstrap_sigma_eff(Son, Non, Soff, Noff, jet_groups, B=args.nboot, seed=args.seed)
    e_boot = np.nanstd(xs, axis=0, ddof=1)
    print(f"  erro bootstrap vs analitico (por limiar): " + ", ".join(f"{g:g}:{eb:.3g}/{ea:.3g}" for g, eb, ea in zip(grid, e_boot, e_seff)))
    e_plot = e_boot
    sel = np.where(m)[0]
    if len(sel) >= 2:
        Cfull, nvalid = sb.cov_from_boot(xs, sel)
        sd = np.sqrt(np.diag(Cfull)); corr = Cfull / np.outer(sd, sd)
        print(f"  replicas validas: {nvalid}/{args.nboot}")
        print("  correlacao entre limiares do plateau (" + ", ".join(f"{grid[i]:g}" for i in sel) + "):")
        for r_ in corr: print("    " + " ".join(f"{v:6.2f}" for v in r_))
        sig_mean, e_sig_mean, chi2c, ndc = sb.gls_const(seff[sel], Cfull)
        chi2_const = (chi2c, ndc)
        try:
            from scipy.stats import chi2 as _c2
            pv = float(_c2.sf(chi2c, ndc)); pvs = f", p = {pv:.3g}"
        except Exception:
            pvs = ""
        print(f"\n  Plateau {lo:g}-{hi:g} GeV (GLS, covariancia completa): sigma_eff = {sig_mean:.4g} +/- {e_sig_mean:.3g} mb")
        print(f"  chi2 da hipotese 'sigma_eff constante' = {chi2c:.2f}/{ndc}{pvs}")
        print("  Se chi2/ndf >> 1: sigma_eff NAO e' constante nessa faixa e a media nao representa um plateau.")
        print("  (toy de calibracao: este erro GLS fica ~15% abaixo da dispersao real; cite o erro x1.2 por prudencia)")
elif m.sum() >= 1:
    wgt = 1 / e_seff[m]**2
    sig_mean = np.sum(wgt * seff[m]) / np.sum(wgt)
    e_sig_mean = 1 / np.sqrt(np.sum(wgt))
    print(f"\n  Plateau {lo:g}-{hi:g} GeV: sigma_eff ~ {sig_mean:.4g} mb  (media ponderada, pontos tratados como independentes)")
    print("  ATENCAO: limiares CUMULATIVOS -> correlacionados; erro e chi2 NAO sao confiaveis. Use --zpartials para o bootstrap.")
print("  Referencia do paper (Pythia, jatos de min-bias): sigma_eff ~ 30 mb")

# =============================================================================
# 4) PLOT
# =============================================================================
fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
a1.errorbar(sig_above[ok], n_pure[ok], xerr=e_sig[ok], yerr=e_n_pure[ok], fmt="o", ms=5, color="k", capsize=2)
for i, t in enumerate(grid):
    if ok[i]: a1.annotate(f"{t:.0f}", (sig_above[i], n_pure[i]), xytext=(5, 5), textcoords="offset points", fontsize=8)
if np.isfinite(sig_mean):
    xg = np.linspace(0, sig_above[ok].max() * 1.1, 100)
    a1.plot(xg, xg / sig_mean, "C1--", label=rf"$\sigma_{{\rm eff}}={sig_mean:.3g}$ mb")
a1.set_xlabel(r"$\sigma_{\rm jet}(p_{tj}>p_{tj,\min})$ [mb]")
a1.set_ylabel(r"$\langle n(p_{tj,\min})\rangle^{\rm pure\text{-}MPI}$")
a1.set_title("Eq. (5): reta pela origem = pocket formula", loc="left"); a1.legend(frameon=False); a1.grid(alpha=.3)
a2.errorbar(grid[ok], seff[ok], yerr=e_plot[ok], fmt="o", ms=5, color="k", capsize=2)
if np.isfinite(sig_mean):
    lab = rf"plateau {lo:g}-{hi:g} GeV: {sig_mean:.3g}"
    if chi2_const: lab += rf"$\pm${e_sig_mean:.2g} mb ($\chi^2$/ndf={chi2_const[0]:.1f}/{chi2_const[1]})"
    else: lab += " mb"
    a2.axhline(sig_mean, color="C1", ls="--", label=lab)
    if chi2_const: a2.axhspan(sig_mean - e_sig_mean, sig_mean + e_sig_mean, color="C1", alpha=0.2)
a2.axhline(30, color="0.6", ls=":", label="PRL (Pythia): ~30 mb")
a2.set_xlabel(r"$p_{tj,\min}$ [GeV]"); a2.set_ylabel(r"$\sigma_{\rm eff}$ [mb]")
a2.set_title(rf"$\sigma_{{\rm eff}}$ por limiar  ($p_T^Z<{cz[2:]}$ GeV)", loc="left"); a2.legend(frameon=False); a2.grid(alpha=.3)
out = os.path.join(args.outdir, f"sigma_eff_extraction_{cz}.png")
fig.savefig(out, dpi=170, bbox_inches="tight"); plt.close(fig); print(f"\nPlot: {out}")

with open(os.path.join(args.outdir, f"sigma_eff_summary_{cz}.txt"), "w") as f:
    f.write(f"# sigma_eff pela eq.(5)  {cz}\n# pt_min sigma_jet err <n>_pure err sigma_eff err\n")
    for i, t in enumerate(grid):
        f.write(f"{t:.2f} {sig_above[i]:.6g} {e_sig[i]:.6g} {n_pure[i]:.6g} {e_n_pure[i]:.6g} {seff[i]:.6g} {e_seff[i]:.6g}\n")
    if np.isfinite(sig_mean):
        f.write(f"#\n# plateau_{lo:g}_{hi:g}  {sig_mean:.6g}  {e_sig_mean:.6g}  " +
                (f"GLS bootstrap chi2/ndf={chi2_const[0]:.4g}/{chi2_const[1]}\n" if chi2_const else "(erro subestimado: limiares correlacionados)\n"))
    if Cfull is not None: np.savetxt(os.path.join(args.outdir, f"sigma_eff_cov_{cz}.txt"), Cfull, header="covariancia (bootstrap) dos limiares do plateau")
print("Concluido.")
