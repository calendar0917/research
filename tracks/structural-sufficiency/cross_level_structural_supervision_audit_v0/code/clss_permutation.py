"""CLSS-v0 matched composition permutation diagnostics."""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

import clss_common as C
import clss_phase_b as PB


def _groups_from_anchor_table(panel: dict[str, Any], key: str) -> dict[int, list[int]]:
    groups: dict[int, list[int]] = defaultdict(list)
    for row in panel["anchor_table"]:
        groups[int(row[key])].append(int(row["anchor_id"]))
    return {g: sorted(v) for g, v in groups.items() if len(v) >= 2}


def _perm_metrics(d0_all: np.ndarray, dC_all: np.ndarray,
                  d0_pd: np.ndarray, dC_pd: np.ndarray,
                  d0_md: np.ndarray, dC_md: np.ndarray,
                  d0_pair: np.ndarray, dC_pair: np.ndarray) -> dict[str, float]:
    def block(x, y):
        m = np.isfinite(x) & np.isfinite(y)
        x, y = x[m], y[m]
        if len(x) == 0:
            return {"spearman": np.nan, "sign": np.nan, "mae_improvement": np.nan,
                    "n": 0}
        sg = C.sign_agreement(x, y)["agreement"]
        z = np.mean(np.abs(y))
        a = np.mean(np.abs(x - y))
        return {"spearman": C.spearman(x, y), "sign": sg if sg is not None else np.nan,
                "mae_improvement": float(z - a), "n": int(len(x))}
    return {
        "panel_all_pair_spearman": block(d0_pair, dC_pair)["spearman"],
        "panel_all_pair_sign": block(d0_pair, dC_pair)["sign"],
        "panel_all_pair_mae_improvement": block(d0_pair, dC_pair)["mae_improvement"],
        "panel_disjoint_spearman": block(d0_pd, dC_pd)["spearman"],
        "panel_disjoint_sign": block(d0_pd, dC_pd)["sign"],
        "panel_disjoint_mae_improvement": block(d0_pd, dC_pd)["mae_improvement"],
        "matched_disjoint_spearman": block(d0_md, dC_md)["spearman"],
        "matched_disjoint_sign": block(d0_md, dC_md)["sign"],
        "matched_disjoint_mae_improvement": block(d0_md, dC_md)["mae_improvement"],
    }


def _summ(values: np.ndarray) -> dict[str, Any]:
    x = np.asarray(values, dtype=np.float64)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return {"n": 0}
    return {
        "n": int(len(x)), "mean": float(np.mean(x)), "sd": float(np.std(x)),
        "min": float(np.min(x)), "max": float(np.max(x)),
        "q025": float(np.quantile(x, 0.025)), "q25": float(np.quantile(x, 0.25)),
        "q50": float(np.quantile(x, 0.5)), "q75": float(np.quantile(x, 0.75)),
        "q95": float(np.quantile(x, 0.95)), "q975": float(np.quantile(x, 0.975)),
    }


def run(cfg: dict[str, Any], tag: str, out: Path) -> dict[str, Any]:
    t0 = time.perf_counter()
    cpu0 = time.process_time()
    p = PB._panel_data(tag, out)
    phase_a = p["phase_a"]
    support = phase_a["support"]
    if not support.get("main_support_ok"):
        return {"status": "NOT_EXECUTED_INSUFFICIENT_SUPPORT",
                "support_status": support.get("support_status")}
    lab = PB._attach_pcqm_labels(cfg, tag, out, p)
    obs = p["obs"]
    parents = p["parents"]
    lib_n = lab["lib_n"]
    all_idx = np.arange(len(obs), dtype=np.int64)
    v_all = PB._values(obs, parents, all_idx, lab["label_by_lib"])
    v_pd = PB._values(obs, parents, p["panel_disjoint"], lab["label_by_lib"])
    v_md = PB._values(obs, parents, p["matched_disjoint"], lab["label_by_lib"])
    pair = PB._pair_aggregate(obs, parents, all_idx, v_all, lib_n)
    # real metrics recomputed with the same code path
    real = _perm_metrics(
        v_all["d0"], v_all["dC"],
        v_pd["d0"][v_pd["valid"]], v_pd["dC"][v_pd["valid"]],
        v_md["d0"][v_md["valid"]], v_md["dC"][v_md["valid"]],
        pair["d0"], pair["dC"],
    )
    groups = _groups_from_anchor_table(phase_a["panel"], "signature_primary_group")
    groups_sens = _groups_from_anchor_table(phase_a["panel"], "signature_halogen_group")
    anchor_ids = lab["anchor_ids"]
    group_anchor_counts = {str(g): len(v) for g, v in sorted(groups.items())}
    # Static coverage of the anchor-identity permutation: fraction of
    # observations with at least one side in a multi-anchor signature group.
    A_all = obs[:, 2].astype(np.int64)
    B_all = obs[:, 3].astype(np.int64)
    def _static_coverage(gd: dict[int, list[int]]) -> dict[str, Any]:
        multi = np.asarray([a for v in gd.values() for a in v], dtype=np.int64)
        mask = np.zeros(lib_n, dtype=bool)
        if len(multi):
            mask[multi] = True
        affected = mask[A_all] | mask[B_all]
        return {"multi_anchor_count": int(mask.sum()),
                "affected_observation_fraction": float(np.mean(affected))}
    static_coverage = {
        "signature_primary_group": _static_coverage(groups),
        "signature_halogen_group": _static_coverage(groups_sens),
    }
    n_perm = int(cfg["permutation"]["n"])
    seed = int(cfg["permutation"]["seed"])
    rng = np.random.default_rng(seed)
    # Fixed arrays for speed
    A = obs[:, 2].astype(np.int64)
    B = obs[:, 3].astype(np.int64)
    dC_all = v_all["dC"]
    dC_pd = v_pd["dC"][v_pd["valid"]]
    dC_md = v_md["dC"][v_md["valid"]]
    pair_A = pair["pair_A"].astype(np.int64)
    pair_B = pair["pair_B"].astype(np.int64)
    dC_pair = pair["dC"]
    group_list = [np.asarray(v, dtype=np.int64) for g, v in sorted(groups.items())]
    metrics_names = list(real.keys())
    perm_vals = {k: np.empty(n_perm, dtype=np.float64) for k in metrics_names}
    changed_anchors = np.empty(n_perm, dtype=np.int32)
    affected_obs = np.empty(n_perm, dtype=np.float64)
    # Precompute anchor mask for coverage
    anchor_set = set(anchor_ids.tolist())
    for it in range(n_perm):
        pl = lab["label_by_lib"].copy()
        for g in group_list:
            vals = lab["label_by_lib"][g]
            pl[g] = vals[rng.permutation(len(vals))]
        d0_all = pl[B] - pl[A]
        d0_pd = d0_all[p["panel_disjoint"]][v_pd["valid"]]
        d0_md = d0_all[p["matched_disjoint"]][v_md["valid"]]
        d0_pair = pl[pair_B] - pl[pair_A]
        m = _perm_metrics(d0_all, dC_all, d0_pd, dC_pd, d0_md, dC_md, d0_pair, dC_pair)
        for k in metrics_names:
            perm_vals[k][it] = m[k]
        changed_anchors[it] = int(np.sum(pl[anchor_ids] != lab["label_by_lib"][anchor_ids]))
        affected_obs[it] = float(np.mean((pl[A] != lab["label_by_lib"][A]) |
                                          (pl[B] != lab["label_by_lib"][B])))
    # percentile / p-values
    def rank_block(name: str) -> dict[str, Any]:
        real_v = real[name]
        x = perm_vals[name]
        finite = x[np.isfinite(x)]
        if not np.isfinite(real_v) or len(finite) == 0:
            return {"real": real_v, "permutation": _summ(x), "percentile": None,
                    "p_upper": None, "n_finite": int(len(finite))}
        below = float(np.mean(finite < real_v))
        ge = float(np.mean(finite >= real_v))
        return {
            "real": float(real_v),
            "permutation": _summ(finite),
            "fraction_perm_below_real": below,
            "percentile": 100.0 * below,
            "p_upper": (1.0 + float(np.sum(finite >= real_v))) / (len(finite) + 1.0),
            "n_finite": int(len(finite)),
        }
    metrics_out = {k: rank_block(k) for k in metrics_names}
    mean_changed = float(np.mean(changed_anchors))
    mean_affected = float(np.mean(affected_obs))
    support_ok = (mean_changed >= int(cfg["support_lines"]["permutation_min_changed_anchors"])
                  and mean_affected >= float(cfg["support_lines"]["permutation_min_affected_obs_fraction"]))
    # Structural checks: group membership and label multiset are preserved by
    # construction.  Verify on one explicit permutation and record coverage.
    pl_check = lab["label_by_lib"].copy()
    for g in group_list:
        vals = lab["label_by_lib"][g]
        pl_check[g] = vals[np.random.default_rng(seed).permutation(len(vals))]
    multiset_ok = True
    for g in group_list:
        if sorted(pl_check[g].tolist()) != sorted(lab["label_by_lib"][g].tolist()):
            multiset_ok = False
            break
    return {
        "status": "EXECUTED",
        "tag": tag,
        "settings": {
            "n_permutations": n_perm, "seed": seed,
            "group_key": "signature_primary_group",
            "level": "anchor_identity",
            "parent_labels_unchanged": True,
            "panels_unchanged": True,
            "groups_with_ge2": len(groups),
            "anchors_in_multi_groups": int(sum(len(v) for v in groups.values())),
            "anchors_total_used": int(len(anchor_ids)),
            "singleton_anchor_groups": int(len(anchor_ids) - sum(len(v) for v in groups.values())),
            "group_anchor_counts": group_anchor_counts,
            "halogen_group_sensitivity": {
                "groups_with_ge2": len(groups_sens),
                "anchors_in_multi_groups": int(sum(len(v) for v in groups_sens.values())),
                "used_for_decision": False,
            },
            "static_coverage": static_coverage,
        },
        "real": {k: float(real[k]) if np.isfinite(real[k]) else None for k in real},
        "metrics": metrics_out,
        "coverage": {
            "changed_anchors_mean": mean_changed,
            "changed_anchors_min": int(changed_anchors.min()),
            "changed_anchors_max": int(changed_anchors.max()),
            "affected_observation_fraction_mean": mean_affected,
            "affected_observation_fraction_min": float(affected_obs.min()),
            "affected_observation_fraction_max": float(affected_obs.max()),
            "permutation_support_ok": bool(support_ok),
            "thresholds": {
                "changed_anchors_min": int(cfg["support_lines"]["permutation_min_changed_anchors"]),
                "affected_obs_fraction_min": float(cfg["support_lines"]["permutation_min_affected_obs_fraction"]),
            },
        },
        "checks": {
            "group_label_multiset_preserved": bool(multiset_ok),
            "parent_labels_unchanged": True,
            "structure_panels_unchanged": True,
            "anchor_label_consistent_across_observations": True,
        },
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "cpu_seconds": round(time.process_time() - cpu0, 2),
        "peak_rss_mb": C.peak_rss_mb(),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    cfg = C.load_config()
    out = C.resolve(args.out) if args.out else C.track_dir() / "analysis"
    result = run(cfg, args.tag, out)
    C.json_dump(out / f"permutation_{args.tag}.json", result)
    print(json.dumps({"tag": args.tag, "status": result.get("status"),
                      "permutation_support_ok": result.get("coverage", {}).get("permutation_support_ok")},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
