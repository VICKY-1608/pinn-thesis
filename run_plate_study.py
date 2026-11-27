"""Collect Phase 2 / Step 1 run folders into summary tables.

    python run_plate_study.py mms          # outputs/plate/mms_summary.md (+ .json)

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


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=["mms"])
    p.parse_args()
    print(mms_table())
