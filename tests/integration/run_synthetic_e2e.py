#!/usr/bin/env python3
"""
Suíte ponta-a-ponta com dados sintéticos ("fakes") e auditoria estática de
caminhos, scripts (.sh) e arquivos Condor (.sub) para o projeto MPI_Zjet.

Execução:
    python3 tests/integration/run_synthetic_e2e.py
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import config.paths as cfg_paths
from analysis.common.io.onoff_common import Acc, EDGES, config_arrays


def _run(cmd, cwd=None, expect_fail=False, env_extra=None):
    env = os.environ.copy()
    env["MPLBACKEND"] = "Agg"
    env["MPLCONFIGDIR"] = str(Path(tempfile.gettempdir()) / "mplconfig_e2e")
    env["PYTHONPATH"] = str(REPO_ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    if env_extra:
        env.update(env_extra)
    proc = subprocess.run(
        cmd,
        cwd=str(cwd or REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if expect_fail:
        if proc.returncode == 0:
            raise AssertionError(
                f"Esperava falha (returncode != 0), mas retornou 0:\nCMD: {cmd}\nSTDOUT:\n{proc.stdout}"
            )
        return proc
    if proc.returncode != 0:
        raise AssertionError(
            f"Comando falhou (rc={proc.returncode}):\nCMD: {cmd}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return proc


def suite_1_paths_condor_and_scripts(tmp: Path) -> None:
    print("\n=== SUITE 1: Auditoria de config/paths.py, .sub, .sh e hardcodes ===")

    # 1a) config/paths.py (isola os.environ para nao ser sobrescrito por config/cern.env ativo)
    env_file = tmp / "cern.env"
    env_file.write_text(
        'PROJECT_BASE="/tmp/proj_test"\n'
        'AFS_BASE="$PROJECT_BASE/afs"\n'
        'EOS_BASE="/tmp/eos_test"\n'
        'OUTPUT_BASE="$PROJECT_BASE/out"\n',
        encoding="utf-8",
    )
    path_keys = ("PROJECT_BASE", "AFS_BASE", "EOS_BASE", "EOS_USER_BASE", "OUTPUT_BASE")
    saved_env = {k: os.environ.pop(k) for k in path_keys if k in os.environ}
    try:
        cfg = cfg_paths.load_config(env_file=env_file)
        assert cfg["AFS_BASE"] == "/tmp/proj_test/afs", cfg
        assert cfg["OUTPUT_BASE"] == "/tmp/proj_test/out", cfg

        os.environ["OUTPUT_BASE"] = "/override/out"
        assert cfg_paths.get_path("OUTPUT_BASE", env_file=env_file) == "/override/out"
    finally:
        for k in path_keys:
            os.environ.pop(k, None)
        os.environ.update(saved_env)

    # 1b) Auditar todos os .sub migrados
    sub_files = sorted(
        list((REPO_ROOT / "analysis").glob("*/condor/*.sub"))
        + list((REPO_ROOT / "mc_generation" / "powheg" / "condor").glob("*.sub"))
        + [REPO_ROOT / "mc_generation" / "pythia8" / "condor" / "submit_gen_j_hardqcd_cp5.sub"]
        + list((REPO_ROOT / "batch" / "templates").glob("*.sub*"))
    )
    assert sub_files, "Nenhum arquivo .sub encontrado"
    for sf in sub_files:
        txt = sf.read_text(encoding="utf-8")
        for line in txt.splitlines():
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            if s.lower().startswith("include"):
                inc_path = s.split(":", 1)[1].strip()
                target = (sf.parent / inc_path).resolve()
                ex = Path(str(target) + ".example")
                assert target.exists() or ex.exists(), f"{sf}: include ausente: {inc_path}"
            elif s.lower().startswith("executable") and sf.suffix == ".sub":
                exe = s.split("=", 1)[1].strip()
                if "$(" not in exe:
                    assert (sf.parent / exe).exists(), f"{sf}: executable ausente: {exe}"
        # checa transfer_input_files (multilinha com '\')
        m = re.search(r"transfer_input_files\s*=\s*(.+?)(?:\n[a-zA-Z_+\s]+=|\Z)", txt, re.S)
        if m and sf.suffix == ".sub":
            block = m.group(1).replace("\\\n", " ").replace("\\", " ")
            for item in block.split(","):
                it = item.strip()
                if not it or "$(" in it:
                    continue
                assert (sf.parent / it).exists(), f"{sf}: transfer_input_files ausente: {it}"

    # 1c) Auditar todos os .sh migrados (shebang, blocos if/fi, for/done, scripts/modulos Python)
    sh_files = (
        sorted((REPO_ROOT / "batch" / "scripts").glob("*.sh"))
        + sorted((REPO_ROOT / "analysis").glob("*/scripts/*.sh"))
        + sorted((REPO_ROOT / "mc_generation" / "powheg" / "scripts").glob("*.sh"))
        + sorted((REPO_ROOT / "mc_generation" / "pythia8" / "scripts").glob("*.sh"))
        + [
            REPO_ROOT / "analysis" / "experimental" / "machine_learning" / "features" / "run_features.sh",
            REPO_ROOT / "tests" / "physics" / "powheg_hooks_validation" / "run_hooks_comparison.sh",
        ]
    )
    for sh in sh_files:
        assert sh.exists(), f"Script ausente: {sh}"
        txt = sh.read_text(encoding="utf-8")
        assert txt.startswith("#!/bin/bash") or txt.startswith("#!/usr/bin/env bash"), f"{sh}: sem shebang bash"
        # Contagem simples de if/fi fora de comentarios
        lines = [ln.strip() for ln in txt.splitlines() if ln.strip() and not ln.strip().startswith("#")]
        n_if = sum(1 for ln in lines if re.match(r"^if\b", ln) or "; then" in ln and "elif " not in ln)
        n_fi = sum(1 for ln in lines if ln == "fi" or ln.endswith("; fi"))
        assert n_if == n_fi, f"{sh}: desbalanceamento if ({n_if}) != fi ({n_fi})"
        for mod in re.findall(r"python3?\s+-m\s+([A-Za-z0-9_.]+)", txt):
            mod_path = REPO_ROOT / (mod.replace(".", "/") + ".py")
            assert mod_path.exists(), f"{sh}: modulo inexistente: {mod} ({mod_path})"

    # 1d) Checar ausencia de caminhos pessoais fixos no codigo migrado
    bad_pat = re.compile(r"/afs/cern\.ch/user/m/mgeralde|/eos/cms/store/group/phys_smp/ec/mgeralde")
    for folder in ("config", "batch", "analysis/common", "analysis/sigma_eff_prl", "analysis/event_mixing",
                   "analysis/dps_template_fit", "analysis/prd_observables", "analysis/prl_observables",
                   "analysis/experimental", "mc_generation/validation",
                   "mc_generation/powheg/condor", "mc_generation/powheg/scripts", "mc_generation/pythia8/scripts"):
        for f in (REPO_ROOT / folder).rglob("*"):
            if f.name in ("cern.env", "condor_paths.inc"):
                continue
            if f.is_file() and f.suffix in (".py", ".sh", ".sub", ".env", ".example"):
                content = f.read_text(encoding="utf-8", errors="ignore")
                assert not bad_pat.search(content), f"Caminho pessoal hardcoded em {f}"

    print(f"  PASS: {len(sub_files)} .sub, {len(sh_files)} .sh, config/paths.py e 0 hardcodes.")


def suite_2_sigma_eff_prl(tmp: Path) -> None:
    print("\n=== SUITE 2: sigma_eff_prl (verdade: sigma_eff=30.0 mb, r15/2=1.0) ===")
    d_part = tmp / "sigeff_partials"
    d_sjet = tmp / "sjet_partials"
    d_jet_hepmc = tmp / "hardqcd_hepmc"
    d_out = tmp / "sigeff_out"
    d_r152 = tmp / "r152_out"
    for p in (d_part, d_sjet, d_jet_hepmc, d_out, d_r152):
        p.mkdir(parents=True, exist_ok=True)

    grid = np.array([15.0, 20.0, 25.0, 30.0, 40.0, 50.0])
    bins_ptz = np.arange(0.0, 31.0, 1.0)
    rng = np.random.default_rng(123)

    # Taxas verdadeiras: sigma_jet / n_pure = 30.0 mb
    sig_jet_true = np.array([0.80, 0.36, 0.18, 0.09, 0.03, 0.012])
    n_off_rate = np.array([0.010, 0.008, 0.005, 0.003, 0.0012, 0.0006])
    n_pure_true = sig_jet_true / 30.0

    meta = {
        "meta_jet_r": np.array([0.4]),
        "meta_jet_y_max": np.array([2.0]),
        "meta_use_rap": np.array([1.0]),
        "meta_track_pt_min": np.array([0.5]),
        "meta_track_eta_max": np.array([2.4]),
        "meta_area_sub": np.array([0.0]),
        "meta_raw_margin": np.array([5.0]),
        "meta_muon_pt_min": np.array([27.0]),
        "meta_muon_eta_max": np.array([2.5]),
        "meta_mz_lo": np.array([66.0]),
        "meta_mz_hi": np.array([116.0]),
        "meta_cz_tight": np.array([2.0]),
        "meta_cz_loose": np.array([15.0]),
    }

    n_jobs = 6
    for lab in ("on", "off"):
        for j in range(n_jobs):
            nz2 = 10000.0 + rng.normal(0.0, 50.0)
            nz15 = 40000.0 + rng.normal(0.0, 100.0)
            fluct = 1.0 + rng.normal(0.0, 0.015, size=len(grid))
            rate = (n_off_rate + (n_pure_true if lab == "on" else 0.0)) * fluct
            sw2 = rate * nz2
            sw15 = rate * nz15
            hist_w = np.full(len(bins_ptz) - 1, 1500.0 if lab == "on" else 1600.0)
            payload = dict(
                bins_njets_above=grid,
                bins_ptz_hist=bins_ptz,
                ptz_hist_sumw=hist_w,
                ptz_hist_n=hist_w.copy(),
                n_events_total=np.array([100000.0]),
                ptz_cz2_norm=np.array([nz2]),
                ptz_cz2_norm2=np.array([nz2]),
                n_cz2=np.array([nz2]),
                ptz_cz15_norm=np.array([nz15]),
                ptz_cz15_norm2=np.array([nz15]),
                n_cz15=np.array([nz15]),
                njets_above_cz2_sumw=sw2,
                njets_above_cz2_sumw2=sw2,
                njets_above_cz2_ally_sumw=sw2,
                njets_above_cz2_ally_sumw2=sw2,
                njets_above_cz15_sumw=sw15,
                njets_above_cz15_sumw2=sw15,
                njets_above_cz15_ally_sumw=sw15,
                njets_above_cz15_ally_sumw2=sw15,
                **meta,
            )
            np.savez(d_part / f"partial_sigeff_{lab}_{j:02d}.npz", **payload)

    # 4 arquivos HardQCD (2 bins pTHat, 2 arquivos cada) somando sig_jet_true
    bins_cfg = [(15, 30, 0.70), (30, -1, 0.30)]
    for b_idx, (plo, phi, frac) in enumerate(bins_cfg):
        for f_idx in range(2):
            stem = f"hardqcd_pthat{plo}_{phi}_{f_idx:02d}"
            hepmc_path = d_jet_hepmc / f"{stem}.hepmc.gz"
            hepmc_path.write_bytes(b"")
            n_ev = 10000
            sigma_gen = 1.0  # mb -> w = 1.0 / 20000 por arquivo -> S1 por arquivo = 10000 * frac * sig_jet_true
            (d_jet_hepmc / f"{stem}.hepmc.gz.xsec.json").write_text(
                json.dumps({"pthat_min": plo, "pthat_max": phi, "mpi": "on", "sigma_gen_mb": sigma_gen, "n_written": n_ev}),
                encoding="utf-8",
            )
            s1 = n_ev * frac * sig_jet_true
            np.savez(
                d_sjet / f"partial_sjet_{stem}.npz",
                grid=grid,
                S1=s1,
                S2=s1,
                n_events=np.array([n_ev]),
                jet_r=np.array([0.4]),
                jet_y_max=np.array([2.0]),
                use_rap=np.array([1.0]),
                track_pt_min=np.array([0.5]),
                track_eta_max=np.array([2.4]),
                area_sub=np.array([0.0]),
                raw_margin=np.array([5.0]),
            )

    merged_npz = tmp / "merged_sigeff.npz"
    _run([sys.executable, "-m", "analysis.sigma_eff_prl.src.merge_sigma_eff", str(d_part), str(merged_npz)])
    assert merged_npz.exists()

    # Executa sem --pt-min-grid (testando resolucao via metadados)
    proc_ext = _run([
        sys.executable, "-m", "analysis.sigma_eff_prl.src.extract_sigma_eff",
        str(merged_npz), str(d_jet_hepmc), str(d_out),
        "--partials", str(d_sjet), "--fit-pt-range", "15", "50", "--nboot", "200",
    ])
    summary = (d_out / "sigma_eff_summary_cz2.txt").read_text(encoding="utf-8")
    m = re.search(r"plateau_15_50\s+([0-9.]+)\s+(?:\+/-\s+)?([0-9.]+)", summary)
    assert m, f"Plateau nao encontrado em:\n{summary}"
    seff_est = float(m.group(1))
    assert abs(seff_est - 30.0) < 2.5, f"sigma_eff={seff_est} longe de 30.0 mb"

    # Teste negativo: grade CLI divergente deve abortar
    _run([
        sys.executable, "-m", "analysis.sigma_eff_prl.src.extract_sigma_eff",
        str(merged_npz), str(d_jet_hepmc), str(d_out),
        "--partials", str(d_sjet), "--pt-min-grid", "15", "22", "30",
    ], expect_fail=True)

    # r_15/2 e check_onoff
    _run([
        sys.executable, "-m", "analysis.sigma_eff_prl.src.extract_r152",
        str(merged_npz), str(d_r152), "--fit-pt-range", "15", "50", "--nboot", "200",
    ])
    r_sum = (d_r152 / "r152_summary.txt").read_text(encoding="utf-8")
    mr = re.search(r"GLS_15_50\s+([0-9.]+)\s+(?:\+/-\s+)?([0-9.eE+-]+)", r_sum)
    assert mr, f"r152 GLS nao encontrado em:\n{r_sum}"
    r_est = float(mr.group(1))
    assert abs(r_est - 1.0) < 0.15, f"r152={r_est} longe de 1.0"

    _run([sys.executable, "-m", "analysis.sigma_eff_prl.src.check_onoff", str(merged_npz), "--nsplit", "20", "--nboot", "80"])
    print(f"  PASS: sigma_eff={seff_est:.2f} mb (esp. 30.0), r15/2={r_est:.3f} (esp. 1.0), negativo OK.")


def suite_3_dps_template_fit(tmp: Path) -> None:
    print("\n=== SUITE 3: dps_template_fit (verdade: f_DPS=0.80, sigma_eff=30.0 mb) ===")
    d_part = tmp / "onoffmix_partials"
    d_fit = tmp / "fit_out"
    d_sjet = tmp / "fit_sjet"
    d_json = tmp / "fit_json"
    for p in (d_part, d_fit, d_sjet, d_json):
        p.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(77)
    n_thr = len(config_arrays()["thr_grid"])
    n_above = np.zeros(n_thr)
    sigma_sel = 0.05  # mb -> T = 0.05 mb por Z0j
    f0 = 0.85
    # Taxa por Z0j: r_off/f0 = 0.00035, r_dps/f0 = 0.00141667 => D = f0*T/30 = 0.85*0.05/30 = 0.00141667 -> f_DPS = 0.8019
    n_jobs = 6
    n_z0j_job = 10000

    def sample_obs(kind):
        if kind == "off":
            dpt = float(np.clip(rng.normal(0.65, 0.18), 0.05, 0.95))
            ds = float(np.clip(rng.normal(0.8, 0.5), 0.05, math.pi - 0.05))
            dphi = float(np.clip(rng.normal(1.2, 0.6), 0.05, math.pi - 0.05))
        else:
            dpt = float(np.clip(rng.normal(0.22, 0.12), 0.02, 0.95))
            ds = float(np.clip(rng.normal(2.2, 0.5), 0.05, math.pi - 0.05))
            dphi = float(np.clip(rng.normal(2.7, 0.35), 0.05, math.pi - 0.05))
        return {"dptrel": dpt, "ds": ds, "dphijj": dphi}

    for j in range(n_jobs):
        acc_on, acc_off, acc_mix = Acc(), Acc(), Acc()
        # N_Z0j = 100000, N_Z1j = 17500 -> f0 ~ 0.85; para sigma_eff = 30.0 mb com T = 0.05 mb:
        # N_dps = 100000 * 0.05 / 30.0 = 167 eventos; para f_DPS = 0.80 -> N_off = 42 eventos
        acc_on, acc_off, acc_mix = Acc(), Acc(), Acc()
        n_z0j = 100000
        for _ in range(10000):
            acc_on.fill(10.0, 5.0, 0, {"dptrel": 0.0, "ds": 0.0, "dphijj": 0.0}, n_above)
            acc_off.fill(10.0, 5.0, 0, {"dptrel": 0.0, "ds": 0.0, "dphijj": 0.0}, n_above)
        for _ in range(1750):
            acc_on.fill(10.0, 5.0, 1, {"dptrel": 0.0, "ds": 0.0, "dphijj": 0.0}, n_above)
            acc_off.fill(10.0, 5.0, 1, {"dptrel": 0.0, "ds": 0.0, "dphijj": 0.0}, n_above)
        n_off_ev = int(rng.poisson(42))
        n_dps_ev = int(rng.poisson(167))
        for _ in range(n_off_ev):
            o = sample_obs("off")
            acc_off.fill(1.0, 5.0, 2, o, n_above)
            acc_on.fill(1.0, 5.0, 2, o, n_above)
        for _ in range(n_dps_ev):
            o = sample_obs("mix")
            acc_on.fill(1.0, 5.0, 2, o, n_above)
        # No mix: w_par = sigma_sel * N_Z0j -> T = sum(S_mix) / nz0 = sigma_sel = 0.05 mb
        n_mix_ev = 400
        w_mix = sigma_sel * n_z0j / n_mix_ev
        for _ in range(n_mix_ev):
            acc_mix.fill(w_mix, 5.0, 2, sample_obs("mix"), n_above)

        base_cfg = config_arrays()
        np.savez(d_part / f"partial_onoffmix_on_{j:02d}.npz", **acc_on.d, **base_cfg)
        np.savez(d_part / f"partial_onoffmix_off_{j:02d}.npz", **acc_off.d, **base_cfg)
        np.savez(
            d_part / f"partial_onoffmix_mix_{j:02d}.npz",
            **acc_mix.d,
            **base_cfg,
            mix_N=np.array([1]),
            mix_sigma_sel_mb=np.array([sigma_sel]),
            mix_neff_partners=np.array([5000.0]),
        )

    merged_v2 = tmp / "merged_v2.npz"
    _run([sys.executable, "-m", "analysis.dps_template_fit.src.ana_onoffmix_merge_v2", str(d_part), str(merged_v2)])
    assert merged_v2.exists()

    _run([
        sys.executable, "-m", "analysis.dps_template_fit.src.fit_fdps",
        str(merged_v2), "--cut", "cz10", "--sel", "ge2", "--obs", "dptrel", "ds", "--outdir", str(d_fit),
    ])
    fit_json = d_fit / "fit_v3_results_cz10_ge2.json"
    res = json.loads(fit_json.read_text(encoding="utf-8"))[0]
    assert res["rate_fit"]["f0_cov_propagated"] is True
    f_rate = res["rate_fit"]["f_dps"]
    sig_rate = res["rate_fit"]["sigma_eff"]
    assert abs(f_rate - 0.80) < 0.08, f"f_rate={f_rate} longe de 0.80"
    assert abs(sig_rate - 30.0) < 5.0, f"sig_rate={sig_rate} longe de 30.0"

    # Sidecars + sjet para extract_sigma_2j e extract_sigma_eff
    s_grid = np.array([15.0, 20.0, 25.0])
    stem = "hardqcd_bin15_30"
    (d_json / f"{stem}.hepmc.gz.xsec.json").write_text(
        json.dumps({"pthat_min": 15, "pthat_max": 30, "sigma_gen_mb": 1.0, "n_written": 10000}),
        encoding="utf-8",
    )
    np.savez(
        d_sjet / f"partial_sjet_{stem}.npz",
        grid=s_grid,
        E2=np.array([800, 500, 200]),
        E2_excl=np.array([700, 450, 180]),
        n_events=np.array([10000]),
    )
    _run([
        sys.executable, "-m", "analysis.dps_template_fit.src.extract_sigma_2j",
        "--sjet-dir", str(d_sjet), "--json-dir", str(d_json), "--threshold", "20.0",
    ])
    _run([
        sys.executable, "-m", "analysis.dps_template_fit.src.extract_sigma_eff",
        "--sel", "ge2", "--cut", "cz10", "--fit-method", "rate_fit",
        "--fit-json", str(fit_json), "--onoff-npz", str(merged_v2),
        "--sjet-dir", str(d_sjet), "--json-dir", str(d_json),
    ])
    # Teste negativo DECISION-001: --sel eq2 com JSON ge2 deve abortar
    _run([
        sys.executable, "-m", "analysis.dps_template_fit.src.extract_sigma_eff",
        "--sel", "eq2", "--cut", "cz10", "--fit-method", "rate_fit",
        "--fit-json", str(fit_json), "--onoff-npz", str(merged_v2),
        "--sjet-dir", str(d_sjet), "--json-dir", str(d_json),
    ], expect_fail=True)
    print(f"  PASS: f_DPS={f_rate:.3f} (esp. ~0.80), sigma_eff={sig_rate:.2f} mb (esp. 30.0), eq2/ge2 guard OK.")


def suite_4_event_mixing(tmp: Path) -> None:
    print("\n=== SUITE 4: event_mixing (make_file_list_mixing + val_merge) ===")
    d_z = tmp / "mix_zonly"
    d_dj = tmp / "mix_hardqcd"
    d_z.mkdir(); d_dj.mkdir()
    for i in range(3):
        (d_z / f"zonly_{i:02d}.hepmc.gz").write_bytes(b"")
    for plo, phi in ((15, 20), (20, 30)):
        for i in range(2):
            fp = d_dj / f"hqcd_pthat{plo}_{phi}_{i:02d}.hepmc.gz"
            fp.write_bytes(b"")
            (d_dj / f"hqcd_pthat{plo}_{phi}_{i:02d}.hepmc.gz.xsec.json").write_text(
                json.dumps({"pthat_min": plo, "pthat_max": phi, "sigma_gen_mb": 0.1}),
                encoding="utf-8",
            )
    # Orfao sem sidecar (deve ser ignorado)
    (d_dj / "hqcd_pthat15_20_orphan.hepmc.gz").write_bytes(b"")

    flist = tmp / "file_list_mixing.txt"
    _run([
        sys.executable, str(REPO_ROOT / "analysis" / "event_mixing" / "scripts" / "make_file_list_mixing.py"),
        "--z-dir", str(d_z), "--dijet-dirs", str(d_dj), "--files-per-bin", "1", "--output", str(flist), "--seed", "42",
    ])
    lines = [ln.strip() for ln in flist.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == 2, f"Esperava 2 linhas, obteve {len(lines)}"
    assert all("orphan" not in ln for ln in lines)

    # val_merge.py
    vz, vd, vc, vout = tmp / "vz", tmp / "vd", tmp / "vc", tmp / "vout"
    for p in (vz, vd, vc, vout):
        p.mkdir()

    z_obs_bins = {
        "ptz": np.linspace(0, 50, 11),
        "ptzlow": np.linspace(0, 15, 16),
        "etaz": np.linspace(-3, 3, 13),
        "phiz": np.linspace(-math.pi, math.pi, 13),
        "mass": np.linspace(60, 120, 13),
        "mu1pt": np.linspace(20, 80, 13),
        "mu2pt": np.linspace(20, 80, 13),
    }
    z_base = {f"b__{k}": v for k, v in z_obs_bins.items()}
    for scn in ("all", "clean", "clean_lowptz"):
        z_base[f"n__{scn}"] = np.array([100.0, 100.0, 100.0])
        for k, b in z_obs_bins.items():
            arr = np.full(len(b) - 1, 100.0 / (len(b) - 1))
            z_base[f"h__{scn}__{k}__sumw"] = arr
            z_base[f"h__{scn}__{k}__sumw2"] = arr
    np.savez(vz / "partial_val_zside_zonly_00.npz", **z_base)

    zm_base = {f"b__{k}": v for k, v in z_obs_bins.items()}
    zm_base["n__mix"] = np.array([100.0, 100.0, 100.0])
    zm_base["meta__nbad"] = np.array([0.0])
    for k, b in z_obs_bins.items():
        arr = np.full(len(b) - 1, 100.0 / (len(b) - 1))
        zm_base[f"h__mix__{k}__sumw"] = arr
        zm_base[f"h__mix__{k}__sumw2"] = arr
    np.savez(vz / "partial_val_zside_mix_00.npz", **zm_base)

    d_obs_bins = {
        "ptj1": np.linspace(20, 80, 13),
        "ptj2": np.linspace(20, 80, 13),
        "etaj1": np.linspace(-2.5, 2.5, 11),
        "etaj2": np.linspace(-2.5, 2.5, 11),
        "dphi_jj": np.linspace(0, math.pi, 13),
        "mjj": np.linspace(40, 200, 13),
    }
    thr = np.array([15.0, 20.0, 30.0])
    for idx in range(2):
        dd = {f"b__{k}": v for k, v in d_obs_bins.items()}
        dd["meta__bin"] = np.array([15.0, 30.0])
        dd["sj__thr"] = thr
        dd["sj__sumwn"] = np.array([0.05, 0.02, 0.005])
        dd["sel__sumw"] = np.array([0.05])
        dd["n__dijet"] = np.array([100.0, 0.05, 0.0005])
        for k, b in d_obs_bins.items():
            arr = np.full(len(b) - 1, 0.05 / (len(b) - 1))
            dd[f"h__dijet__{k}__sumw"] = arr
            dd[f"h__dijet__{k}__sumw2"] = arr * 0.01
        np.savez(vd / f"partial_val_dijet_dijet_{idx:02d}.npz", **dd)

        dm = {f"b__{k}": v for k, v in d_obs_bins.items()}
        dm["meta__npart"] = np.array([1])
        dm["meta__sigeff"] = np.array([30.0])
        dm["meta__zw"] = np.array([100.0])
        dm["meta__sigsel"] = np.array([0.05])
        dm["sj__thr"] = thr
        dm["sj__sumwn"] = np.array([0.05, 0.02, 0.005]) * (100.0 / 30.0)
        dm["n__mix"] = np.array([100.0, 100.0, 100.0])
        for k, b in d_obs_bins.items():
            arr = np.full(len(b) - 1, 100.0 / (len(b) - 1))
            dm[f"h__mix__{k}__sumw"] = arr
            dm[f"h__mix__{k}__sumw2"] = arr
        np.savez(vd / f"partial_val_dijet_mix_{idx:02d}.npz", **dm)

    c_obs_bins = {
        "dphi_zjj": np.linspace(0, math.pi, 11),
        "dphi_zjj_sep": np.linspace(0, math.pi, 11),
        "dphi_jj": np.linspace(0, math.pi, 11),
        "ptj1": np.linspace(20, 80, 11),
        "ptj2": np.linspace(20, 80, 11),
        "ptjj": np.linspace(0, 80, 11),
    }
    for lab in ("on", "off", "mix"):
        dc = {f"b__{k}": v for k, v in c_obs_bins.items()}
        dc["fn__nread"] = np.array([1000.0])
        dc["fn__nz"] = np.array([500.0])
        dc["fn__n2j"] = np.array([200.0])
        for scn in ("all", "cz10"):
            dc[f"n__{scn}"] = np.array([200.0, 200.0, 200.0])
            for k, b in c_obs_bins.items():
                arr = np.full(len(b) - 1, 200.0 / (len(b) - 1))
                dc[f"h__{scn}__{k}__sumw"] = arr
                dc[f"h__{scn}__{k}__sumw2"] = arr
        np.savez(vc / f"partial_val_combined_{lab}_00.npz", **dc)

    _run([
        sys.executable, str(REPO_ROOT / "analysis" / "event_mixing" / "src" / "val_merge.py"),
        str(vz), str(vd), str(vc), "--outdir", str(vout),
    ])
    assert (vout / "VAL_summary.json").exists() and (vout / "VAL_summary.txt").exists()
    print("  PASS: make_file_list_mixing + val_merge executados e VAL_summary.{txt,json} gerados.")


def suite_5_prd_and_prl_observables(tmp: Path) -> None:
    print("\n=== SUITE 5: prd_observables & prl_observables ===")
    d_prd = tmp / "prd_npz"
    d_prd_cwd = tmp / "prd_cwd"
    d_prl = tmp / "prl_npz"
    d_prl_cwd = tmp / "prl_cwd"
    for p in (d_prd, d_prd_cwd, d_prl, d_prl_cwd):
        p.mkdir(parents=True, exist_ok=True)

    b_mult = np.arange(0, 8, 1, dtype=float)
    b_dpt = np.linspace(0, 1, 11)
    b_ds = np.linspace(0, math.pi, 11)
    for lab in ("on", "off"):
        for j in range(2):
            d = dict(
                bins_multiplicity=b_mult,
                bins_delta_pt_rel=b_dpt,
                bins_delta_s=b_ds,
            )
            for p in ("inc", "enh"):
                for o, b in (("mult", b_mult), ("dpt", b_dpt), ("ds", b_ds)):
                    arr = np.full(len(b) - 1, 50.0 if lab == "on" else 40.0)
                    d[f"{p}_{o}_sumw"] = arr
                    d[f"{p}_{o}_sumw2"] = arr
                    d[f"total_w_{p}_{o}"] = np.array([arr.sum()])
            np.savez(d_prd / f"partial_prd_{lab}_{j:02d}.npz", **d)

    _run([sys.executable, str(REPO_ROOT / "analysis" / "prd_observables" / "src" / "ana_zjets_MPIobs_prd_merge.py"), str(d_prd)], cwd=d_prd_cwd)
    _run([sys.executable, str(REPO_ROOT / "analysis" / "prd_observables" / "src" / "stats_prd.py"), str(d_prd)], cwd=d_prd_cwd)
    assert (d_prd / "statistics_summary.txt").exists()

    # PRL
    b_ptz = np.linspace(0, 40, 9)
    b_ptj = np.arange(0, 61, 5, dtype=float)
    b_dphi = np.linspace(0, math.pi, 11)
    n_ptz, n_ptj, n_dphi = len(b_ptz) - 1, len(b_ptj) - 1, len(b_dphi) - 1
    for lab in ("on", "off"):
        for j in range(3):
            w_f = 2.0 if lab == "on" else 1.0
            cum = np.linspace(1.0, 0.05, 100) * 100.0 * w_f
            np.savez(
                d_prl / f"partial_prl_{lab}_{j:02d}.npz",
                bins_ptz=b_ptz,
                bins_ptj=b_ptj,
                bins_dphi=b_dphi,
                fig2_sumw=np.full(n_ptz, 100.0),
                fig2_sumw2=np.full(n_ptz, 100.0),
                fig2_sumwpT=np.full(n_ptz, 300.0 * w_f),
                fig2_sumwpT2=np.full(n_ptz, 1000.0 * w_f),
                fig3_sumw=np.full(n_ptj, 20.0 * w_f),
                fig3_sumw2=np.full(n_ptj, 20.0 * w_f),
                norm_fig3=np.array([500.0]),
                fig4_sumw=np.full(n_ptj, 20.0 * w_f),
                fig4_sumw2=np.full(n_ptj, 20.0 * w_f),
                norm_fig4=np.array([2000.0]),
                fig4_ally_sumw=np.full(n_ptj, 22.0 * w_f),
                fig4_ally_sumw2=np.full(n_ptj, 22.0 * w_f),
                fig3_cum_sumw=cum,
                fig3_cum_sumw2=cum,
                fig4_cum_sumw=cum * 4.0,
                fig4_cum_sumw2=cum * 4.0,
                fig4_ally_cum_sumw=cum * 4.0,
                fig4_ally_cum_sumw2=cum * 4.0,
                fig5_sumw=np.full(n_dphi, 30.0 * w_f),
                fig5_sumw2=np.full(n_dphi, 30.0 * w_f),
                fig5_highpt_sumw=np.full(n_dphi, 10.0 * w_f),
                fig5_highpt_sumw2=np.full(n_dphi, 10.0 * w_f),
                fig5_cls_sumw=np.full((5, n_dphi), 5.0 * w_f),
                fig5_cls_sumw2=np.full((5, n_dphi), 5.0 * w_f),
                fig5_cls_sumw_highpt=np.full((5, n_dphi), 2.0 * w_f),
                fig5_cls_sumw2_highpt=np.full((5, n_dphi), 2.0 * w_f),
            )

    _run([sys.executable, str(REPO_ROOT / "analysis" / "prl_observables" / "src" / "ana_zjets_PRL_merge.py"), str(d_prl)], cwd=d_prl_cwd)
    assert any(d_prl_cwd.glob("*.png")), "Nenhum PNG gerado por ana_zjets_PRL_merge.py"
    print("  PASS: prd_observables (merge+stats) e prl_observables (merge+plots) executados.")


def suite_6_check_lhe(tmp: Path) -> None:
    print("\n=== SUITE 6: mc_generation/validation/check_lhe_zjets.py (LHE fake) ===")
    lhe_dir = tmp / "lhe"
    out_dir = tmp / "lhe_out"
    lhe_dir.mkdir()
    lhe_file = lhe_dir / "zj_zmumu_prd_NLO_10000evts_0001.lhe"

    # 20 eventos validos com Z->mu+mu- (pT>27, |eta|<2.5, m~91.2) + 1 ou 2 partons
    ev_blocks = []
    for i in range(20):
        w = -1.0 if i == 0 else 1.0
        pt_p = 1.5 if i < 10 else 32.0
        n_par = 5 if i < 10 else 6
        block = [
            "<event>",
            f" {n_par} 1 {w:.6e} 9.1188e+01 7.5468e-03 1.1800e-01",
            "   21 -1 0 0 501 502  0.0  0.0  100.0  100.0  0.0 0. 9.",
            "   21 -1 0 0 502 501  0.0  0.0 -100.0  100.0  0.0 0. 9.",
            "   13  1 1 2   0   0  45.6  0.0   0.0   45.6  0.105 0. 9.",
            f"  -13  1 1 2   0   0 {-45.6 + pt_p:.3f}  0.0   0.0  {abs(-45.6 + pt_p):.3f}  0.105 0. 9.",
            f"   21  1 1 2 501 502 {-pt_p:.3f}  0.0   0.0  {pt_p:.3f}  0.0 0. 9.",
        ]
        if n_par == 6:
            block.append("   21  1 1 2 502 501  2.0  1.0   0.0   2.236  0.0 0. 9.")
        block.append("</event>")
        ev_blocks.append("\n".join(block))

    lhe_text = "<LesHouchesEvents version=\"3.0\">\n" + "\n".join(ev_blocks) + "\n</LesHouchesEvents>\n"
    lhe_file.write_text(lhe_text, encoding="utf-8")

    _run([
        sys.executable, str(REPO_ROOT / "mc_generation" / "validation" / "check_lhe_zjets.py"),
        "--lhe-dir", str(lhe_dir), "--nfiles", "1", "--workers", "1", "--out", str(out_dir),
    ])
    assert (out_dir / "lhe_diagnostic.png").exists() and (out_dir / "lhe_cols.npz").exists()
    print("  PASS: check_lhe_zjets.py processou LHE sintético e gerou lhe_diagnostic.png.")


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="mpi_zjet_e2e_") as td:
        tmp = Path(td)
        suite_1_paths_condor_and_scripts(tmp)
        suite_2_sigma_eff_prl(tmp)
        suite_3_dps_template_fit(tmp)
        suite_4_event_mixing(tmp)
        suite_5_prd_and_prl_observables(tmp)
        suite_6_check_lhe(tmp)
    print("\nALL_SYNTHETIC_E2E_SUITES: PASS (6/6)")


if __name__ == "__main__":
    main()
