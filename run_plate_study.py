"""Collect Phase 2 / Step 1 run folders into summary tables.

    python run_plate_study.py mms                     # outputs/plate/mms_summary.md (+ .json)
    python run_plate_study.py fe --material glass     # FE mesh convergence + reference .npz

Runs themselves are produced by run_plate.py (one process per run, sequential).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path("outputs/plate")
FIELDS = ("u", "v", "sxx", "syy", "sxy")
TARGET = 1e-2
# Wall time of this run is not meaningful: the machine was suspended / under memory
# pressure while it ran (log shows ~41 000 s vs ~1 700 s for the same run at theta = 0).
WALL_INVALID = {"mms_carbon_th30_mixed_fixed_seed0"}
# Peak RAM of runs that started before memory logging existed, read from the OS
# (Win32_Process.PeakWorkingSetSize) while the process was alive.
PEAK_FROM_OS = {"mms_carbon_th30_mixed_fixed_seed0": 541.0}


def _runs(prefix: str):
    for d in sorted(ROOT.glob(f"{prefix}_*")):
        if (d / "metrics.json").exists() and not d.name.endswith("_quick"):
            cfg = json.loads((d / "config.json").read_text())
            yield d, cfg, json.loads((d / "metrics.json").read_text())


def mms_table() -> str:
    rows, data = [], []
    head = ("| θ | form | weighting | " + " | ".join(FIELDS) + " | max | pass (<1e-2) | "
            "σ from C·ε(u) (mixed): xx / yy / xy | final loss | wall [min] | peak RAM [MB] |")
    rows += [head, "|" + "---|" * (head.count("|") - 1)]
    entries = []
    for d, cfg, m in _runs("mms"):
        a, e = cfg["args"], m["rel_l2"]
        entries.append((float(a["theta"]), a["form"], a["weighting"], d, m, e))
    order = {"fixed": 0, "ntk": 1, "lra": 2}
    for th, form, wt, d, m, e in sorted(entries, key=lambda t: (t[0], t[1], order[t[2]])):
        worst = max(e[k] for k in FIELDS)
        sC = " / ".join(f"{e[k + '_C']:.2e}" for k in ("sxx", "syy", "sxy")) if "sxx_C" in e else "n/a"
        loss = sum(m["final_lambdas"][k] * m["final_terms"][k] for k in m["final_terms"])
        wall = "n/a*" if d.name in WALL_INVALID else f"{m['wall_time_s'] / 60:.0f}"
        peak = m.get("memory_mb", {}).get("peak_rss") or PEAK_FROM_OS.get(d.name)
        peak_s = "not logged" if peak is None else (f"{peak:.0f}" + ("†" if d.name in PEAK_FROM_OS else ""))
        rows.append(f"| {th:g}° | {form} | {wt} | " + " | ".join(f"{e[k]:.2e}" for k in FIELDS)
                    + f" | {worst:.2e} | {'yes' if worst < TARGET else '**no**'} | {sC} | {loss:.2e} | {wall} | {peak_s} |")
        data.append({"run": d.name, "theta": th, "form": form, "weighting": wt, **e, "max": worst,
                     "wall_min": None if d.name in WALL_INVALID else m["wall_time_s"] / 60, "peak_ram_mb": peak})
    notes = ("\n\n\\* wall time invalid (machine suspended / under memory pressure during the run).  "
             "\n† peak working set read from the OS while the process ran (started before per-run memory logging).  "
             "\n'not logged': theta = 0 runs predate the memory logging.\n")
    md = "\n".join(rows)
    (ROOT / "mms_summary.md").write_text("# MMS relative L2 errors (101x101 grid, unit square, carbon/epoxy)\n\n"
                                         + md + notes, encoding="utf-8")
    (ROOT / "mms_summary.json").write_text(json.dumps(data, indent=2))
    return md + notes


def fe_study(material: str, levels: int = 6) -> str:
    """FE mesh-convergence study for the quarter plate with a hole (d/W = 0.2, theta = 0).
    Level k: h_hole = R / (8 * 2^k), h_far = 0.15 / 2^min(k, 4), size grows away from the hole with
    slope 0.25 / 2^max(k - 4, 0) (beyond level 4 the ring just outside the hole is refined too).
    The finest level is saved as the reference used to judge the PINN."""
    import shutil
    import time

    import numpy as np
    import torch

    import plate_pinn  # noqa: F401
    from plate_pinn.fem import FEReference, solve_hole, tan_fwc, _polar
    from plate_pinn.material import CARBON_EPOXY, GLASS_EPOXY, Lamina, lamina_stiffness, lekhnitskii_kt_inf
    from plate_pinn.memory import memory_mb
    from plate_pinn.metrics import FIELDS
    from plate_pinn.plotting import plot_scf_convergence
    from plate_pinn.problems import hole_problem

    lam = {"glass": GLASS_EPOXY, "carbon": CARBON_EPOXY}[material]
    out = ROOT / "fe" / material
    out.mkdir(parents=True, exist_ok=True)
    prob = hole_problem(lam, 0.0)
    W, H, R = 1.0, 1.0, prob.meta["R"]
    C = np.asarray(prob.meta["C_hat"])
    kinf = lekhnitskii_kt_inf(lam)

    refs, rows = [], []
    for k in range(levels):
        h_hole, h_far, growth = R / (8 * 2**k), 0.15 / 2 ** min(k, 4), 0.25 / 2 ** max(k - 4, 0)
        t0 = time.time()
        ref = solve_hole(C, W, H, R, h_hole, h_far, meta={"material": material, "level": k}, growth=growth)
        ref.meta["solve_s"] = time.time() - t0
        ref.save(out / f"level{k}.npz")
        refs.append(ref)
        print(f"level {k}: h_hole = R/{8 * 2**k}, dofs {ref.meta['n_dofs']}, SCF {ref.meta['scf']:.5f}, "
              f"peak {ref.meta['peak_sxx_hole']:.5f}, {ref.meta['solve_s']:.1f}s, rss {memory_mb()['rss']:.0f} MB", flush=True)
    shutil.copy(out / f"level{levels - 1}.npz", out / "reference.npz")

    # Field differences of each level vs the finest: whole domain (101x101 grid) and hole band R < r < 2R.
    _, _, _, xy = prob.domain.grid(101)
    band, _, _ = _polar(R, 2 * R, 81, 181)
    fin_g, fin_b = refs[-1](xy.numpy()), refs[-1](band)
    rel = lambda a, b: float(np.linalg.norm(a - b) / np.linalg.norm(b))  # noqa: E731
    head = ("| level | h at hole | h far | growth | elements | dofs | SCF = σxx(0,R)/σ0 | peak σxx on hole (angle) | "
            "ΔSCF vs previous | max field diff vs finest, whole plate | max field diff vs finest, R<r<2R | σyy, σxy at (0,R) (should be 0) |")
    lines = [head, "|" + "---|" * (head.count("|") - 1)]
    data = []
    for k, ref in enumerate(refs):
        m = ref.meta
        g, b = ref(xy.numpy()), ref(band)
        dg = {f: rel(g[f], fin_g[f]) for f in FIELDS}
        db = {f: rel(b[f], fin_b[f]) for f in FIELDS}
        i0 = ref.node_index((0.0, R))
        s_yy, s_xy = ref.dofs["syy"][i0], ref.dofs["sxy"][i0]
        dscf = "" if k == 0 else f"{m['scf'] - refs[k - 1].meta['scf']:+.2e}"
        last = k == len(refs) - 1
        lines.append(f"| {k} | R/{8 * 2**k} | {m['h_far']:.4f} | {m['growth']:g} | {m['n_elements']} | {m['n_dofs']} | {m['scf']:.5f} | "
                     f"{m['peak_sxx_hole']:.5f} ({m['peak_sxx_hole_angle_deg']:.1f}°) | {dscf} | "
                     + ("reference |" if last else f"{max(dg.values()):.1e} ({max(dg, key=dg.get)}) |")
                     + ("reference |" if last else f"{max(db.values()):.1e} ({max(db, key=db.get)}) |")
                     + f" {s_yy:+.1e}, {s_xy:+.1e} |")
        data.append({**m, "diff_vs_finest_grid": dg, "diff_vs_finest_band": db, "syy_at_A": s_yy, "sxy_at_A": s_xy})

    s = [r.meta["scf"] for r in refs[-3:]]
    order = np.log2(abs(s[1] - s[0]) / abs(s[2] - s[1])) if s[2] != s[1] else float("nan")
    rich = s[2] + (s[2] - s[1]) / (2**order - 1) if np.isfinite(order) and order > 0 else float("nan")

    # Sanity checks on a large plate (d/W = 0.04): isotropic (Kirsch, K_T = 3) and this material (Lekhnitskii).
    big = {}
    iso = np.array([[1, 0.3, 0], [0.3, 1, 0], [0, 0, 0.35]]) / (1 - 0.09)
    iso[2, 2] = 1 / (2 * 1.3)
    for name, Cb, kref in (("isotropic", iso, 3.0), (material, C, kinf)):
        r = solve_hole(Cb, 5.0, 5.0, 0.2, 0.2 / 128, 0.3)
        big[name] = {"scf": r.meta["scf"], "K_T_inf": kref, "tan_fwc_d/W=0.04": tan_fwc(kref, 0.04), "dofs": r.meta["n_dofs"]}

    strip = {}
    for name, Cb, kref in (("isotropic", iso, 3.0), (material, C, kinf)):
        strip[name] = {"tan": tan_fwc(kref, 0.2)}
        for L in (1, 2, 4):
            strip[name][f"L{L}"] = solve_hole(Cb, float(L), 1.0, R, R / 128, 0.04).meta["scf"]
    tan = tan_fwc(kinf, 0.2)
    plot_scf_convergence(np.array([r.meta["h_hole"] / R for r in refs]), np.array([r.meta["scf"] for r in refs]),
                         kt_inf=kinf, out=out / "fe_scf_convergence.png",
                         title=f"{material}/epoxy, quarter plate W = H = 1, R = 0.2 (d/W = 0.2), P2")
    txt = (f"# FE mesh convergence: {material}/epoxy, plate with hole (d/W = 0.2, H/W = 1), P2, theta = 0\n\n"
           + "\n".join(lines)
           + f"\n\nObserved order of SCF convergence (last 3 levels): {order:.2f}; Richardson-extrapolated SCF: {rich:.5f} "
             f"(finest vs extrapolated: {abs(s[2] - rich) / rich:.1e}).\n\n"
           f"Sanity checks:\n\n"
           f"* Lekhnitskii K_T∞ (infinite plate) = {kinf:.4f}; Tan (1988) finite-width correction for d/W = 0.2 "
           f"(long strip) gives K_T = {tan:.4f} (+{100 * (tan / kinf - 1):.1f} %). The model plate is short (length = width), "
           f"which raises K_T further, so the FE value is expected above {tan:.2f}.\n"
           + "".join(f"* Large plate W = H = 5, R = 0.2 (d/W = 0.04), {n}: FE SCF {v['scf']:.4f} vs K_T∞ {v['K_T_inf']:.4f} "
                     f"(Tan FWC for d/W = 0.04: {v['tan_fwc_d/W=0.04']:.4f}).\n" for n, v in big.items())
           + "\nFinite-length effect (d/W = 0.2): FE SCF for loaded-edge distance L = 1, 2, 4 (half-width 1; "
             "the model has L = 1), h = R/128:\n\n| material | Tan FWC (long strip) | L = 1 | L = 2 | L = 4 |\n|---|---|---|---|---|\n"
           + "".join(f"| {n} | {v['tan']:.4f} | {v['L1']:.4f} | {v['L2']:.4f} | {v['L4']:.4f} |\n" for n, v in strip.items()))
    (out / "fe_convergence.md").write_text(txt, encoding="utf-8")
    (out / "fe_convergence.json").write_text(json.dumps({"levels": data, "order": order, "richardson_scf": rich,
                                                         "K_T_inf": kinf, "tan_fwc_dW0.2": tan, "large_plate": big, "finite_length": strip},
                                                        indent=2, default=float))
    return txt


def hole_table(material: str = "glass") -> str:
    """PINN vs FE for the hole problem: one row per run folder hole_<material>_* (quick runs excluded)."""
    head = ("| run | form | change vs baseline | u | v | σxx | σyy | σxy | max near hole (R<r<2R) | "
            "SCF PINN | SCF FE | SCF error | σxx on hole edge (rel L2) | final loss | wall [min] | peak RAM [MB] |")
    rows = [head, "|" + "---|" * (head.count("|") - 1)]
    data = []
    for d, cfg, m in _runs(f"hole_{material}"):
        a, e, sc = cfg["args"], m["rel_l2"], m["scf"]
        change = []
        if a.get("hole_grading", "1.0") != "1.0":
            change.append(f"radial grading p = {a['hole_grading']}")
        if a.get("rar_every", "0") != "0":
            change.append(f"RAR every {a['rar_every']} (+{a['rar_add']})")
        if a.get("hard_bc") == "True":
            change.append("hard BCs")
        if a.get("features", "none") != "none":
            change.append(f"Fourier m = {a['fourier_m']}, σ = {a['fourier_sigma']}")
        if a.get("lbfgs", "5000") != "3000" or a.get("adam", "6000") != "2000":
            change.append(f"{a['adam']} Adam + {a['lbfgs']} L-BFGS")
        if a.get("lbfgs_chunk", "0") != "0":
            change.append(f"L-BFGS chunks of {a['lbfgs_chunk']} on fresh sets")
        change = ", ".join(change) or "–"
        nh = max(sc["near_hole_rel_l2"].values())
        loss = sum(m["final_lambdas"][k] * m["final_terms"][k] for k in m["final_terms"])
        peak = m.get("memory_mb", {}).get("peak_rss")
        rows.append(f"| {a.get('tag') or 'main'} | {a['form']} | {change} | " + " | ".join(f"{e[k]:.2e}" for k in FIELDS)
                    + f" | {nh:.2e} | {sc['pinn']['scf']:.4f} | {sc['fe']['scf']:.4f} | {100 * sc['scf_rel_err']:.1f} % | "
                    f"{sc['hole_edge_rel_l2_sxx']:.2e} | {loss:.2e} | {m['wall_time_s'] / 60:.0f} | "
                    + ("n/a" if peak is None else f"{peak:.0f}") + " |")
        data.append({"run": d.name, "change": change, **e, "near_hole": sc["near_hole_rel_l2"], "scf": sc})
    md = "\n".join(rows)
    (ROOT / f"hole_{material}_summary.md").write_text(f"# Hole problem, {material}/epoxy: PINN vs FE\n\n" + md + "\n",
                                                      encoding="utf-8")
    (ROOT / f"hole_{material}_summary.json").write_text(json.dumps(data, indent=2))
    return md


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=["mms", "fe", "hole"])
    p.add_argument("--material", choices=["glass", "carbon"], default="glass")
    p.add_argument("--levels", type=int, default=6)
    a = p.parse_args()
    print(mms_table() if a.what == "mms" else fe_study(a.material, a.levels) if a.what == "fe" else hole_table(a.material))
