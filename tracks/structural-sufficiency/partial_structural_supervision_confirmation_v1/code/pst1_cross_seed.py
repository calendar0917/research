"""Cross-seed comparison of the seed-0 (v0) and seed-1 (v1) results.

Reads only frozen artefacts: the committed v0 analysis/predictions and this
round's frozen seed-1 predictions/analysis.  No model prediction is averaged;
only scalar metrics and paired absolute-error differences are compared.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

import pst1_common as C  # noqa: E402
import zct_support as ZS  # noqa: E402

CKPTS = ("best_M", "final")
ARMS = ("PART", "CONTROL")
TABLE_METRICS = (
    "q_target_part_mae",
    "q_target_control_mae",
    "delta_target",
    "delta_background",
    "did",
    "delta_target_top5_removed",
    "valid_all_delta",
    "valid_with_h_delta",
)


def _rank(a: np.ndarray) -> np.ndarray:
    r = np.argsort(np.argsort(a)).astype(np.float64)
    return r - r.mean()


def paired_stats(d0: np.ndarray, d1: np.ndarray) -> dict[str, Any]:
    """Cross-seed statistics of two per-molecule paired error differences."""
    d0 = np.asarray(d0, dtype=np.float64)
    d1 = np.asarray(d1, dtype=np.float64)
    if d0.size != d1.size or d0.size == 0:
        raise ValueError("paired arrays must be non-empty and equal length")
    r0, r1 = _rank(d0), _rank(d1)
    den = float(np.sqrt((r0 * r0).sum() * (r1 * r1).sum()))
    both_improve = (d0 < 0) & (d1 < 0)
    only0 = (d0 < 0) & ~(d1 < 0)
    only1 = (d1 < 0) & ~(d0 < 0)
    both_worse = (d0 > 0) & (d1 > 0)
    other = ~(both_improve | only0 | only1 | both_worse)
    either = only0 | only1 | both_improve
    return {
        "n": int(d0.size),
        "pearson": float(np.corrcoef(d0, d1)[0, 1]) if d0.size > 1 else float("nan"),
        "spearman": float((r0 * r1).sum() / den) if den > 0 else float("nan"),
        "mean_delta_seed0": float(d0.mean()),
        "mean_delta_seed1": float(d1.mean()),
        "n_both_improve": int(both_improve.sum()),
        "frac_both_improve": float(both_improve.mean()),
        "n_only_seed0_improves": int(only0.sum()),
        "frac_only_seed0_improves": float(only0.mean()),
        "n_only_seed1_improves": int(only1.sum()),
        "frac_only_seed1_improves": float(only1.mean()),
        "n_both_worse": int(both_worse.sum()),
        "frac_both_worse": float(both_worse.mean()),
        "n_other_or_tie": int(other.sum()),
        "frac_other_or_tie": float(other.mean()),
        "n_either_seed_improves": int(either.sum()),
        "frac_either_seed_improves": float(either.mean()),
    }


def _load_preds(seed: int) -> dict[tuple[str, str], dict[str, np.ndarray]]:
    if seed == C.V0_SEED:
        freeze = C.json_load(C.V0_PREDICTIONS_FREEZE)
    else:
        freeze = C.json_load(C.ANALYSIS / "predictions_freeze.json")
    if int(freeze.get("seed", C.V0_SEED if seed == C.V0_SEED else -1)) != int(seed):
        raise RuntimeError(f"prediction freeze seed mismatch for seed {seed}")
    out = {}
    for rec in freeze["preds"]:
        path = Path(rec["path"])
        path = path if path.is_absolute() else C.REPO / path
        got = C.sha256_file(path)
        if got != rec["sha256"]:
            raise RuntimeError(f"frozen prediction hash changed: {path}")
        with np.load(path, allow_pickle=False) as z:
            out[(rec["arm"], rec["which"])] = {k: np.asarray(z[k], dtype=np.float64) for k in z.files}
    return out


def _analysis(seed: int) -> dict[str, Any]:
    path = C.V0_ANALYSIS_JSON if seed == C.V0_SEED else C.ANALYSIS / "analysis.json"
    return C.json_load(path)


def _table_cell(an: dict[str, Any], which: str) -> dict[str, float]:
    g = an["groups"]["q_target"][which]
    v = an["valid"][which]
    return {
        "q_target_part_mae": g["mae_part"],
        "q_target_control_mae": g["mae_control"],
        "delta_target": an["primary"][which]["delta_target"],
        "delta_background": an["primary"][which]["delta_background"],
        "did": an["primary"][which]["did"],
        "delta_target_top5_removed": an["primary"][which]["q_target_after_removing_5_largest_abs_pairs"],
        "valid_all_delta": v["delta"],
        "valid_with_h_delta": v["with_h"]["delta"],
    }


def _same_direction(a: float, b: float) -> bool:
    return bool((a < 0 and b < 0) or (a > 0 and b > 0) or (a == 0 and b == 0))


def cross_seed() -> dict[str, Any]:
    t0 = time.perf_counter()
    sup, _ = ZS.load_support()
    q_target = np.asarray(sup["q_target"], dtype=np.int64)
    y = C.train_labels()[q_target]
    preds = {0: _load_preds(0), 1: _load_preds(1)}
    an = {0: _analysis(0), 1: _analysis(1)}

    table = {which: {m: {"seed0": _table_cell(an[0], which)[m],
                         "seed1": _table_cell(an[1], which)[m]}
                     for m in TABLE_METRICS}
             for which in CKPTS}

    # per-molecule paired absolute-error differences on the same Q_target rows
    diffs = {}
    for which in CKPTS:
        d = {}
        for seed in (0, 1):
            a = preds[seed][("PART", which)]["q_target"]
            b = preds[seed][("CONTROL", which)]["q_target"]
            d[seed] = np.abs(a - y) - np.abs(b - y)
        diffs[which] = d

    per_molecule = {which: paired_stats(diffs[which][0], diffs[which][1]) for which in CKPTS}

    # per-key comparison on the common evaluable keys (partial support, >= 5 molecules)
    common = []
    for k, v in an[1]["per_key"].items():
        v0 = an[0]["per_key"].get(k)
        if v0 is None:
            continue
        if not (v["has_partial_support"] and v0["has_partial_support"]):
            continue
        if v["n_q_target_molecules"] < 5 or v0["n_q_target_molecules"] < 5:
            continue
        if v["best_M"] is None or v0["best_M"] is None:
            continue
        common.append(k)
    common = sorted(common, key=int)
    per_key = {"n_common_keys": len(common), "target_keys": [int(k) for k in common]}
    for which in CKPTS:
        g0 = np.asarray([-an[0]["per_key"][k][which]["delta"] for k in common], dtype=np.float64)
        g1 = np.asarray([-an[1]["per_key"][k][which]["delta"] for k in common], dtype=np.float64)
        r0, r1 = _rank(g0), _rank(g1)
        den = float(np.sqrt((r0 * r0).sum() * (r1 * r1).sum()))
        both = (g0 > 0) & (g1 > 0)
        per_key[which] = {
            "n_keys": int(len(common)),
            "n_both_improve": int(both.sum()),
            "frac_both_improve": float(both.mean()) if len(common) else float("nan"),
            "n_seed0_improve": int((g0 > 0).sum()),
            "n_seed1_improve": int((g1 > 0).sum()),
            "pearson_gain": float(np.corrcoef(g0, g1)[0, 1]) if len(common) > 1 else float("nan"),
            "spearman_gain": float((r0 * r1).sum() / den) if den > 0 else float("nan"),
            "mean_gain_seed0": float(g0.mean()) if len(common) else float("nan"),
            "mean_gain_seed1": float(g1.mean()) if len(common) else float("nan"),
        }

    effects = {}
    for which in CKPTS:
        dt0 = an[0]["primary"][which]["delta_target"]
        dt1 = an[1]["primary"][which]["delta_target"]
        did0 = an[0]["primary"][which]["did"]
        did1 = an[1]["primary"][which]["did"]
        effects[which] = {
            "delta_target": {"seed0": dt0, "seed1": dt1, "equal_weight_mean": 0.5 * (dt0 + dt1)},
            "did": {"seed0": did0, "seed1": did1, "equal_weight_mean": 0.5 * (did0 + did1)},
        }

    direction = {}
    for which in CKPTS:
        direction[which] = {
            "delta_target_sign": {str(s): float(np.sign(an[s]["primary"][which]["delta_target"]))
                                  for s in (0, 1)},
            "did_sign": {str(s): float(np.sign(an[s]["primary"][which]["did"]))
                         for s in (0, 1)},
            "delta_target_same_direction": _same_direction(
                an[0]["primary"][which]["delta_target"], an[1]["primary"][which]["delta_target"]),
            "did_same_direction": _same_direction(
                an[0]["primary"][which]["did"], an[1]["primary"][which]["did"]),
        }

    valid = {}
    for which in CKPTS:
        valid[which] = {
            "all": {"seed0": an[0]["valid"][which]["delta"], "seed1": an[1]["valid"][which]["delta"],
                    "both_part_better": bool(an[0]["valid"][which]["delta"] < 0
                                             and an[1]["valid"][which]["delta"] < 0)},
            "with_h": {"seed0": an[0]["valid"][which]["with_h"]["delta"],
                       "seed1": an[1]["valid"][which]["with_h"]["delta"]},
            "without_h": {"seed0": an[0]["valid"][which]["without_h"]["delta"],
                          "seed1": an[1]["valid"][which]["without_h"]["delta"]},
        }

    labels = {"seed0": an[0]["decisions"]["label"],
              "seed1": an[1]["decisions"]["label"]}
    if "confirmation" in an[1]["decisions"]:
        labels["seed1_confirmation"] = an[1]["decisions"]["confirmation"]["label"]
        labels["seed1_annotations"] = an[1]["decisions"].get("annotations", [])

    out = {
        "schema": "pst-v1-cross-seed-v1",
        "created_utc": C.utcnow(),
        "seed0_analysis_sha256": C.sha256_file(C.V0_ANALYSIS_JSON),
        "seed1_analysis_sha256": C.sha256_file(C.ANALYSIS / "analysis.json"),
        "table": table,
        "table_metrics": list(TABLE_METRICS),
        "labels": labels,
        "direction_agreement": direction,
        "effect_sizes": effects,
        "per_molecule_q_target": per_molecule,
        "per_key_common_evaluable": per_key,
        "official_valid": valid,
        "note": ("two seeds do not establish a training-randomness confidence interval; "
                 "molecule bootstrap intervals are within-seed sampling diagnostics only; "
                 "no model prediction is averaged"),
        "runtime_seconds": float(time.perf_counter() - t0),
    }
    C.json_dump(C.ANALYSIS / "cross_seed_metrics.json", out)
    C.log(f"[cross-seed] d_target best_M s0={effects['best_M']['delta_target']['seed0']:+.6f} "
          f"s1={effects['best_M']['delta_target']['seed1']:+.6f} | "
          f"DID s0={effects['best_M']['did']['seed0']:+.6f} s1={effects['best_M']['did']['seed1']:+.6f} | "
          f"molecule r={per_molecule['best_M']['pearson']:+.3f} "
          f"both_improve={per_molecule['best_M']['frac_both_improve']:.3f} | "
          f"keys={per_key['n_common_keys']} both={per_key['best_M']['frac_both_improve']:.3f} "
          f"rho={per_key['best_M']['spearman_gain']:+.3f}")
    return out


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.parse_args(argv)
    cross_seed()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
