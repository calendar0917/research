"""Print the current SPBA-v0 run table (works locally and on the GPU host)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import spba_common as C

ORDER = ["COUNT-NORM-LEGACY", "COUNT-Z-LEGACY", "P-COUNT", "P-GINE0", "P-GINE2",
         "P-GINE5", "P-R2", "P-RICE-RAW", "P-RICE-CUM", "R2-EARLY", "R2-UNBIND",
         "R2-GLOBAL-ONLY", "RICE-CUM-LOW"]


def main() -> None:
    print(f"{'arm':20s} {'fit':>7s} {'check':>7s} {'train':>7s} {'valid':>7s} "
          f"{'ep':>4s} {'sec':>6s} {'commit':>9s}")
    seen = list(ORDER)
    if C.RUNS.is_dir():
        seen += sorted(p.name for p in C.RUNS.iterdir() if p.name not in ORDER)
    for arm in seen:
        p = C.RUNS / arm / "report.json"
        if not p.is_file():
            continue
        d = json.loads(p.read_text())
        m = d["metrics_best"]
        print(f"{arm:20s} {m['fit']['rmse']:7.4f} {m['check']['rmse']:7.4f} "
              f"{m['train']['rmse']:7.4f} {m['valid']['rmse']:7.4f} "
              f"{d['best_epoch']:4d} {d['seconds']:6.0f} {d['git']['commit'][:9]}")


if __name__ == "__main__":
    main()
