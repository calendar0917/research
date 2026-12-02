"""Compact dump of every number the final report quotes."""

from __future__ import annotations

import argparse
import json

import numpy as np

import skf_common as S
import skf_train as T


def grid_to(run: dict, horizon: int) -> dict:
    grid = [c for c in run["curve"] if c["epoch"] <= horizon]
    best = min(grid, key=lambda c: (c["valid_mae"], c["epoch"]))
    return {"best": best["valid_mae"], "best_epoch": best["epoch"],
            "endpoint": grid[-1]["valid_mae"]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="*", default=None)
    args = ap.parse_args(argv)
    arms = args.arms or [a for a in T.ARMS
                         if (S.RUNS / f"{a.lower().replace('-', '_')}_s0" / "train.json").exists()]
    print("=== ZINC arms ===")
    print(f"{'arm':6s} {'H':>4s} {'theta':>8s} {'state':>6s} {'cpl':>5s} {'best':>9s} "
          f"{'@ep':>4s} {'endpt':>9s} {'tail3':>9s} {'train@best':>11s} {'gpu_h':>6s}")
    runs = {}
    for arm in arms:
        r = S.read_json(S.RUNS / f"{arm.lower().replace('-', '_')}_s0" / "train.json")
        runs[arm] = r
        print(f"{arm:6s} {r['epochs_requested']:4d} {r['parameters_theta']:8d} "
              f"{r['parameters_state']:6d} {r['parameters_coupling']:5d} "
              f"{r['best_valid']:9.6f} {r['best_epoch']:4d} {r['endpoint_valid']:9.6f} "
              f"{r['mean_last3_grid_valid']:9.6f} "
              f"{r['train_metric_at_best']:11.5f} {r['wall_seconds']/3600:6.3f}")
    print()
    print("=== horizon-matched (up to the I arm's H) ===")
    for i_arm, e_arm in (("I-G", "E-G"), ("I-R", "E-R"), ("I-N", "E-N"),
                         ("I-RC", "E-R"), ("I-NC", "E-N")):
        if i_arm in runs and e_arm in runs:
            h = runs[i_arm]["epochs_requested"]
            gi, ge = grid_to(runs[i_arm], h), grid_to(runs[e_arm], h)
            print(f"{i_arm} vs {e_arm} @H={h}: I best {gi['best']:.6f} (ep {gi['best_epoch']}), "
                  f"E best {ge['best']:.6f} (ep {ge['best_epoch']}) "
                  f"gain_best {ge['best']-gi['best']:+.6f} | endpoint gain "
                  f"{ge['endpoint']-gi['endpoint']:+.6f}")
    for a, b in (("I-R", "I-N"), ("I-RC", "I-NC"), ("I-RC", "I-R"), ("I-NC", "I-N"),
                 ("E-R", "E-N")):
        if a in runs and b in runs:
            ga, gb = grid_to(runs[a], runs[a]["epochs_requested"]), grid_to(runs[b], runs[b]["epochs_requested"])
            print(f"{a} - {b}: best {gb['best']-ga['best']:+.6f} endpoint "
                  f"{gb['endpoint']-ga['endpoint']:+.6f} (a better if negative on best?)")
    print()
    print("=== full-horizon ERM ===")
    for arm in ("BASE", "E-G", "E-R", "E-N"):
        if arm in runs:
            r = runs[arm]
            print(f"{arm}: best {r['best_valid']:.6f} @{r['best_epoch']} "
                  f"endpoint {r['endpoint_valid']:.6f} tail3 {r['mean_last3_grid_valid']:.6f}")
    print()
    diag_path = S.ANALYSIS / "state_inference_summary.json"
    if diag_path.exists():
        d = S.read_json(diag_path)
        print("=== state diagnostics (64 frozen episodes) ===")
        for arm, entry in d["arms"].items():
            e = entry["episode_diagnostics"]
            print(f"{arm}: {e.get('activity_label','erm/base')} "
                  f"rel_red {e['median_relative_reduction']:.4f} "
                  f"rms_pred_change {e['median_rms_pred_change']:.4f} "
                  f"query_MAE solved {e['median_query_mae_solved']:.5f} vs zero "
                  f"{e['median_query_mae_zero']:.5f} rms_u {e['median_rms_u']} "
                  f"rms_w {e['median_rms_w']:.4f} no_accept {e['no_accepted_step_fraction']:.2f} "
                  f"betas {e['beta_acceptance_rate']}")
        print()
        print("=== deployment-state interventions (Valid MAE) ===")
        for arm, entry in d["arms"].items():
            iv = entry.get("interventions")
            if not iv:
                continue
            print(arm, {k: round(v, 6) for k, v in iv["valid_mae"].items()},
                  "pair_rms", {k: round(v, 5) for k, v in iv["pairwise_pred_rms_vs_full"].items()})
    print()
    lipo = sorted(S.RUNS.glob("lipo_*/train.json"))
    if lipo:
        print("=== MolLipo ===")
        for p in lipo:
            r = S.read_json(p)
            print(f"{r['arm']:8s} best {r['best_valid']:.6f} @{r['best_epoch']} "
                  f"endpoint {r['endpoint_valid']:.6f} tail3 {r['mean_last3_grid_valid']:.6f} "
                  f"MAE@best {r['best_valid_mae']:.6f} gpu_h {r['wall_seconds']/3600:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
