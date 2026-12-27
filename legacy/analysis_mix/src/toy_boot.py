import numpy as np, time
import sigma_eff_boot as sb
rng = np.random.default_rng(21)
grid = np.array([15, 18, 20, 25, 30, 35, 40.])
def pareto(n, ptmin, a): return ptmin * (1 - rng.random(n)) ** (-1.0 / a)
def counts(pts): return np.array([(pts > t).sum() for t in grid], float)
NJ, NZ, NF, NEV = 150, 1000, 40, 20000
lam_mpi, lam_bkg = 0.108, 0.02          # n_pure(15) = 0.108*(10/15)^3 = 0.032
kappa, sigma_b = 1.81, 1.0              # sigma_jet(15) = 1.0*1.81*(10/15)^3 = 0.536 mb
seff_true = (sigma_b * kappa) / lam_mpi # = 16.7 mb para TODOS os limiares (mesma forma pareto)
def experiment():
    Son = np.zeros((NJ, len(grid))); Soff = np.zeros_like(Son)
    for j in range(NJ):
        bk = pareto(rng.poisson(lam_bkg * NZ), 10, 4.0)
        Soff[j] = counts(bk)
        Son[j] = counts(np.concatenate([bk, pareto(rng.poisson(lam_mpi * NZ), 10, 3.0)])) if False else \
                 counts(pareto(rng.poisson(lam_bkg * NZ), 10, 4.0)) + counts(pareto(rng.poisson(lam_mpi * NZ), 10, 3.0))
    Non = np.full(NJ, float(NZ)); Noff = Non.copy()
    S1 = np.array([counts(pareto(rng.poisson(kappa * NEV), 10, 3.0)) for _ in range(NF)])
    groups = [dict(sigma_b=sigma_b, S1=S1, N=np.full(NF, float(NEV)))]
    return Son, Non, Soff, Noff, groups
M, B = 150, 400
chi_full, chi_diag, means, errs_gls = [], [], [], []
naive_e, naive_m = [], []
allx = []
t0 = time.time()
for _ in range(M):
    Son, Non, Soff, Noff, groups = experiment()
    sj, npu = sb.point_estimate(Son, Non, Soff, Noff, groups)
    x = sj / npu; allx.append(x)
    xs = sb.bootstrap_sigma_eff(Son, Non, Soff, Noff, groups, B=B, seed=int(rng.integers(1e9)))
    C, _ = sb.cov_from_boot(xs, np.arange(len(grid)))
    m, e, c2, nd = sb.gls_const(x, C); chi_full.append(c2); means.append(m); errs_gls.append(e)
    Cd = np.diag(np.diag(C)); chi_diag.append(sb.gls_const(x, Cd)[2]); naive_e.append(sb.gls_const(x, Cd)[1]); naive_m.append(sb.gls_const(x, Cd)[0])
allx = np.array(allx)
print(f"tempo {time.time()-t0:.0f}s ; sigma_eff verdadeiro = {seff_true:.2f}")
print(f"media dos sigma_eff(15) sobre experimentos = {allx[:,0].mean():.2f}; sigma_eff(40) = {allx[:,-1].mean():.2f}")
print(f"chi2 da constancia (ndf=6): COV COMPLETA media = {np.mean(chi_full):.2f} ; so DIAGONAL media = {np.mean(chi_diag):.2f}")
print(f"plateau GLS: dispersao REAL entre experimentos = {np.std(means,ddof=1):.3f} ; erro GLS citado (medio) = {np.mean(errs_gls):.3f}")
# erro ingenuo (diagonal, media ponderada) citado vs real
naive = []
print(f"media ingenua (pontos independentes): dispersao REAL = {np.std(naive_m,ddof=1):.3f} ; erro ingenuo citado = {np.mean(naive_e):.3f}")
