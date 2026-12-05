"""Render the Task A table (markdown) from the isolated diagnostic JSONs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import sp_common as C

ORDER = ["EXACT", "FULL-DESC", "GLOBAL-128", "SIZE-128", "OCC-128", "RANDOM-128"]
TORDER = ["RAW", "RAW-SCALED", "LOG"]


def rows_of(split: str):
    path = C.ANALYSIS / f"taskA_{split}.json"
    if not path.is_file():
        return None
    d = json.loads(path.read_text())
    return d


def table(split: str) -> str:
    d = rows_of(split)
    if d is None:
        return f"_{split}: Task A not available_\n"
    lines = [f"**{split}** (Fit {d['n_fit_atoms']} atoms / Dev {d['n_dev_atoms']} atoms; "
             f"teacher sha `{d['teacher_sha256'][:16]}…`, atom/row identity verified)\n",
             "| representation | transform | dim | α | Fit R² | **Dev R²** | Dev MSE | solver | rank / cond |",
             "|---|---|---:|---:|---:|---:|---:|---|---|"]
    for rep in ORDER:
        for tr in TORDER:
            rec = d["results"].get(f"{rep}|{tr}")
            if rec is None:
                continue
            r = rec["ridge"]
            conv = r["solver"]["all_converged"]
            des = "/".join(str(i) for i in sorted(set(r["solver"]["istop"])))
            status = "conv" if conv else f"**istop {des} (lower bound)**"
            spec = rec.get("spectrum") or {}
            if spec.get("status") == "computed":
                rank = f"{spec['rank']}/{spec['dim']}, cond {spec['condition']:.1f}"
            else:
                rank = "sparse: not enumerated (LSMR `cond_a` %.1f)" % r["solver"]["max_cond_a"]
            lines.append(f"| `{rep}` | {tr} | {rec['dim']} | {r['alpha']:g} | "
                         f"{r['fit_r2_mean']:.4f} | **{r['dev_r2_mean']:.4f}** | "
                         f"{r['dev_mse']:.4f} | {status} | {rank} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="D0")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    txt = table(args.split)
    if args.out:
        Path(args.out).write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()
