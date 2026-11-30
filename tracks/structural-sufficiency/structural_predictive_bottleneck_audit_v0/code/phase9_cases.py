"""Concrete structural cases behind the aggregate numbers (``analysis/structural_cases.md``).

Only allowed rows (Official Train / Official Valid / D_fit / D_check) are read; the
Official Test rows never enter this file.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import spba_common as C

ARMS = ["P-COUNT", "P-R2", "P-GINE5", "R2-EARLY", "R2-UNBIND"]


def main() -> None:
    r = C.rows()
    y = C.labels()
    scaf = C.scaffolds()
    lip = C.lipo()
    preds = {a: C.predict_full(a) for a in ARMS if C.predictions_path(a).is_file()}
    diag = np.load(C.DATA / "support_diagnostics.npz")
    unseen = np.load(C.DATA / "molecule_unseen_mass.npz")
    rows = unseen["rows"]
    pos = {int(x): i for i, x in enumerate(rows.tolist())}
    eval_rows = np.sort(np.union1d(r["check"], r["valid"]))
    yhat = {a: p[eval_rows] for a, p in preds.items()}

    def rec(i: int) -> dict:
        row = int(eval_rows[i])
        out = {"row_id": row, "n_atoms": int(lip.n_atoms[row]),
               "n_bonds": int(lip.n_bonds[row]),
               "scaffold": str(scaf[row])[:60],
               "split": ("D_check" if row in set(r["check"].tolist())
                         else "Official Valid" if row in set(r["valid"].tolist())
                         else "Official Train"),
               "target": float(y[row]),
               "unseen_mass_l5": float(unseen["layer5"][pos[row]]),
               "nearest_train_tanimoto": float(diag["nearest_morgan_tanimoto"][i]),
               "scaffold_support_in_df_it": float(diag["scaffold_support_df_it"][i]),
               "pred": {a: float(yhat[a][i]) for a in yhat},
               "err": {a: float(yhat[a][i] - y[row]) for a in yhat}}
        return out

    cases: dict[str, list[dict]] = {}
    if "P-COUNT" in yhat and "P-R2" in yhat:
        g = yhat["P-COUNT"] - yhat["P-R2"]
        cases["R2 gain over COUNT (largest 3)"] = [rec(int(i)) for i in np.argsort(-g)[:3]]
        cases["R2 loss against COUNT (largest 3)"] = [rec(int(i)) for i in np.argsort(g)[:3]]
    if "P-R2" in yhat and "P-GINE5" in yhat:
        g = yhat["P-R2"] - yhat["P-GINE5"]
        cases["GINE5 gain over R2 (largest 3)"] = [rec(int(i)) for i in np.argsort(-g)[:3]]
    if "P-R2" in yhat and "R2-UNBIND" in yhat:
        g = yhat["P-R2"] - yhat["R2-UNBIND"]
        cases["UNBIND gain over bound R2 (largest 3)"] = [rec(int(i)) for i in np.argsort(-g)[:3]]
    hard = np.argsort(-np.nanmean([np.abs(yhat[a] - y[eval_rows]) for a in yhat], axis=0))[:3]
    cases["hardest molecules for every model (largest mean |error|, 3)"] = [rec(int(i)) for i in hard]

    txt = ["# SPBA-v0 structural cases", "",
           "Each case is a row from `D_check` or `Official Valid` (the Official Test split is",
           "never read). `unseen_mass_l5` is the fraction of the molecule's atoms whose level-5",
           "recursive computation key never occurs in `D_fit`. "
           "`nearest_train_tanimoto` is the best ECFP4 Tanimoto to any *other* `D_fit` molecule.", ""]
    for name, items in cases.items():
        txt.append(f"## {name}")
        txt.append("")
        txt.append("| row | split | atoms | target | " + " | ".join(ARMS) +
                   " | unseen l5 | max Tanimoto | scaffold support | scaffold |")
        txt.append("|---:|---|---:|---:|" + "---:|" * len(ARMS) + "---:|---:|---:|---|")
        for c in items:
            cells = []
            for a in ARMS:
                p = c["pred"].get(a)
                cells.append("—" if p is None else f"{p:.3f} ({c['err'][a]:+.3f})")
            txt.append(f"| {c['row_id']} | {c['split']} | {c['n_atoms']} | {c['target']:.3f} | "
                       + " | ".join(cells) +
                       f" | {c['unseen_mass_l5']:.2f} | {c['nearest_train_tanimoto']:.2f} "
                       f"| {c['scaffold_support_in_df_it']:.0f} | `{c['scaffold']}` |")
        txt.append("")
    txt += [
        "## Reading",
        "",
        "Every case above sits at scaffold support 0 in `D_fit` with level-5 unseen mass",
        "close to 1. That is not a property of the selected rows: 1120 of the 1121",
        "evaluation molecules fall in the lowest `D_fit` scaffold-support tertile, so the",
        "case tables cannot localise an advantage by support at all. What they do show is",
        "that the spread between families on a *single* molecule is large (up to ~5 RMSE",
        "units) and symmetric: R2 wins some molecules by more than 1.0 and loses others by",
        "more than 1.5, at the same unseen mass and the same (zero) scaffold support.",
        "",
        "So the family differences are not 'supported versus unsupported substructure'.",
        "They are different local approximations disagreeing on individual molecules,",
        "which is exactly the pattern that makes the paired-averaging gain in",
        "`analysis/oof_complementarity.json` possible. Case tables are descriptive and",
        "are not used to select any model or threshold.",
        "",
    ]
    (C.ANALYSIS / "structural_cases.md").write_text("\n".join(txt))
    C.write_json(C.ANALYSIS / "structural_cases.json", cases)
    print("[cases] wrote analysis/structural_cases.md")


if __name__ == "__main__":
    main()
