"""Evidence matrix for the route figure: signed, normalised signals per arm."""

from __future__ import annotations

from typing import Any

import numpy as np

import rs_common as C


def _clip(x: float, scale: float) -> float:
    return float(max(-1.0, min(1.0, x / scale)))


def build() -> dict[str, Any]:
    rows = {(r["split"], r["mode"], r["arm"], r["fit_fraction"]): r
            for r in C.read_json(C.ANALYSIS / "main_table.json")}
    ref = rows.get(("D0", "CORE", "FREE-LOG", 1.0))
    free = float(ref["best_dev"]) if ref else float("nan")
    crit = ["perf_vs_free", "vs_null", "coverage", "label_efficiency",
            "composition", "low_support"]
    arms: dict[str, dict[str, float]] = {}

    def base(key: tuple[str, str, str], frac: float = 1.0) -> dict | None:
        return rows.get((key[0], key[1], key[2], frac))

    def add(name: str, perf: float | None = None, null_gain: float | None = None,
            coverage: float | None = None, label: float | None = None,
            comp: float | None = None, low: float | None = None) -> None:
        arms[name] = {
            "perf_vs_free": _clip(perf, 0.05) if perf is not None else np.nan,
            "vs_null": _clip(null_gain, 0.05) if null_gain is not None else np.nan,
            "coverage": _clip(coverage, 0.05) if coverage is not None else np.nan,
            "label_efficiency": _clip(label, 0.10) if label is not None else np.nan,
            "composition": _clip(comp, 0.10) if comp is not None else np.nan,
            "low_support": _clip(low, 0.05) if low is not None else np.nan,
        }

    def gain(a: tuple[str, str, str], b: tuple[str, str, str], frac: float = 1.0) -> float | None:
        ra, rb = base(a, frac), base(b, frac)
        if not ra or not rb:
            return None
        return float(ra["best_dev"]) - float(rb["best_dev"])

    strat = C.read_json(C.ANALYSIS / "support_stratification.json") if (
        C.ANALYSIS / "support_stratification.json").is_file() else {}
    d0s = strat.get("D0", {}).get("models", {})

    def low_support(key: str) -> float | None:
        row = d0s.get(key)
        if not row or "all" not in row or "low_support_df_bottom20" not in row:
            return None
        return float(row["low_support_df_bottom20"]["rmse"])

    free_low = low_support("CORE/FREE-LOG")

    for arm in ("LINEAR", "COUNT", "FREE-RMS128", "FREE-LOG-RIDGE0.01",
                "FREE-LOG-RIDGE0.1", "SHARE-LIN-REAL", "SHARE-LIN-NULL",
                "SHARE-LIN-XPCA", "SLOT-REAL", "SLOT-NULL", "LOCAL-S",
                "LOCAL-V", "EARLY-S", "PERM-V", "FREE-LOG-K32"):
        r = base(("D0", "CORE", arm))
        if not r:
            continue
        perf = free - float(r["best_dev"])
        null_g = gain(("D0", "CORE", "SHARE-LIN-NULL"), ("D0", "CORE", arm)) \
            if arm.startswith("SHARE") else None
        if arm == "SLOT-REAL":
            null_g = gain(("D0", "CORE", "SLOT-NULL"), ("D0", "CORE", arm))
        low = low_support(f"CORE/{arm}")
        add(arm, perf=perf, null_gain=null_g,
            low=(free_low - low) if (low is not None and free_low is not None) else None)
    for arm in ("SHARE-LIN-REAL", "SHARE-LIN-NULL", "FREE-LOG", "SLOT-REAL",
                "HYBRID-REAL", "HYBRID-NULL", "SHARE-LIN-REAL-K32"):
        r = base(("D0", "ALL", arm))
        if not r:
            continue
        cov = gain(("D0", "CORE", arm), ("D0", "ALL", arm)) \
            if base(("D0", "CORE", arm)) else None
        null_g = None
        if arm.startswith("SHARE-LIN-REAL"):
            null_g = gain(("D0", "ALL", "SHARE-LIN-NULL"), ("D0", "ALL", arm))
        if arm == "HYBRID-REAL":
            null_g = gain(("D0", "ALL", "HYBRID-NULL"), ("D0", "ALL", arm))
        add(f"{arm}[ALL]", perf=free - float(r["best_dev"]), null_gain=null_g,
            coverage=cov)

    lab = {}
    for frac in (0.25, 0.5):
        g = gain(("D0", "CORE", "FREE-LOG"), ("D0", "CORE", "SHARE-LIN-REAL"), frac)
        if g is not None:
            lab[frac] = g
    if lab:
        mean_lab = float(np.mean(list(lab.values())))
        arms["SHARE-LIN-REAL"]["label_efficiency"] = _clip(mean_lab, 0.10)
    comp_gain = gain(("D0", "CORE", "EARLY-S"), ("D0", "CORE", "LOCAL-S"))
    if comp_gain is not None:
        arms.setdefault("FREE-LOG", {})["composition"] = _clip(comp_gain, 0.10)
        arms["LOCAL-S"]["composition"] = _clip(comp_gain, 0.10)
        arms["LOCAL-V"]["composition"] = _clip(comp_gain, 0.10)
        arms["EARLY-S"]["composition"] = _clip(comp_gain, 0.10)

    payload = {"criteria": crit, "arms": arms,
               "free_dev_rmse": free,
               "note": "signed normalised signals from D0 Dev comparisons; "
                       "positive always means the arm is better"}
    C.write_json(C.ANALYSIS / "evidence_matrix.json", payload)
    return payload


if __name__ == "__main__":
    build()
