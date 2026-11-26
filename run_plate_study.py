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


def _runs(prefix: str):
    for d in sorted(ROOT.glob(f"{prefix}_*")):
        if (d / "metrics.json").exists() and not d.name.endswith("_quick"):
            cfg = json.loads((d / "config.json").read_text())
            yield d, cfg, json.loads((d / "metrics.json").read_text())


def mms_table() -> str:
    rows, data = [], []
    head = ("| form | weighting | " + " | ".join(FIELDS) + " | max | pass (<1e-2) | "
            "σ from C·ε(u) (mixed): xx / yy / xy | L-BFGS final loss | wall [min] |")
    rows += [head, "|" + "---|" * (head.count("|") - 1)]
    for d, cfg, m in _runs("mms"):
        a, e = cfg["args"], m["rel_l2"]
        worst = max(e[k] for k in FIELDS)
        sC = " / ".join(f"{e[k + '_C']:.2e}" for k in ("sxx", "syy", "sxy")) if "sxx_C" in e else "n/a"
        loss = sum(m["final_lambdas"][k] * m["final_terms"][k] for k in m["final_terms"])
        rows.append(f"| {a['form']} | {a['weighting']} | " + " | ".join(f"{e[k]:.2e}" for k in FIELDS)
                    + f" | {worst:.2e} | {'yes' if worst < TARGET else '**no**'} | {sC} | {loss:.2e} | {m['wall_time_s'] / 60:.0f} |")
        data.append({"run": d.name, "form": a["form"], "weighting": a["weighting"], **e, "max": worst})
    md = "\n".join(rows)
    (ROOT / "mms_summary.md").write_text("# MMS relative L2 errors (101x101 grid, unit square)\n\n" + md + "\n", encoding="utf-8")
    (ROOT / "mms_summary.json").write_text(json.dumps(data, indent=2))
    return md


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=["mms"])
    p.parse_args()
    print(mms_table())
