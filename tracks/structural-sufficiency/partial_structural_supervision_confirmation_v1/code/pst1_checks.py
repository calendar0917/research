"""Pre-training verification for the seed-1 confirmation round (CPU only).

Every check is a content check against the frozen seed-0 artefacts.  Nothing
here trains, reads a label for selection, or writes into a historical round.
The result is written to ``analysis/preflight.json`` **before** any GPU job.
"""

from __future__ import annotations

import argparse
import hashlib
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

import pst1_common as C  # noqa: E402
import ad_common as AC  # noqa: E402
import ad_data as D  # noqa: E402
import zct_support as ZS  # noqa: E402
import zct_train as ZT  # noqa: E402


def _norm_audit(audit: Mapping[str, Any]) -> dict[str, Any]:
    volatile = {"created_utc", "git", "runtime_seconds"}
    return {k: v for k, v in audit.items() if k not in volatile}


def batch_signature(batches: Sequence[tuple[np.ndarray, np.ndarray]]) -> dict[str, Any]:
    sizes = np.asarray([[len(b), len(d)] for b, d in batches], dtype=np.int64)
    h = hashlib.sha256()
    h.update(sizes.tobytes())
    for b, _ in batches:
        h.update(np.asarray(b, dtype=np.int64).tobytes())
    return {
        "size_sha256": hashlib.sha256(sizes.tobytes()).hexdigest(),
        "b0_rows_sha256": h.hexdigest(),
        "n_batches": int(len(batches)),
        "b0_slots": int(sizes[:, 0].sum()),
        "donor_slots": int(sizes[:, 1].sum()),
    }


def h_support_counts(rows: np.ndarray, keys: Mapping[str, np.ndarray]) -> dict[str, Any]:
    """Recompute complete-H support from molecule k2 key ids (independent check)."""
    sup, _ = ZS.load_support()
    target = set(int(k) for k in np.asarray(sup["target_keys"], dtype=np.int64).tolist())
    off2 = np.asarray(keys["mol_k2_off"], dtype=np.int64)
    mol_k2 = np.asarray(keys["mol_k2"], dtype=np.int64)
    n_with = 0
    n_keys = 0
    for m in np.asarray(rows, dtype=np.int64).tolist():
        present = set(mol_k2[off2[m]:off2[m + 1]].tolist()) & target
        if present:
            n_with += 1
            n_keys += len(present)
    return {"n_molecules": int(rows.size), "n_with_complete_h": int(n_with),
            "n_h_key_instances": int(n_keys)}


def _load_v0_train(arm: str) -> dict[str, Any]:
    return C.json_load(C.V0_RUNS / f"{arm}_s0" / "train.json")


def check_assets() -> dict[str, Any]:
    out: dict[str, Any] = {"schema": "pst-v1-preflight-v1", "created_utc": C.utcnow(),
                           "round": C.ROUND_ID, "checks": {}, "failed": []}

    def record(name: str, ok: bool, **detail: Any) -> None:
        out["checks"][name] = {"pass": bool(ok), **detail}
        if not ok:
            out["failed"].append(name)

    # ---- files and file-level identity -------------------------------------
    donor_path = C.DONOR_SELECTION
    audit_path = C.SUPPORT_AUDIT
    partial_path = C.PARTIAL_ENVS
    record("donor_selection_exists", donor_path.exists(), path=C.repo_rel(donor_path))
    record("support_audit_exists", audit_path.exists(), path=C.repo_rel(audit_path))
    if donor_path.exists():
        donor_sha = C.sha256_file(donor_path)
        record("donor_selection_sha256", donor_sha == C.EXPECTED_DONOR_SELECTION_SHA256,
               got=donor_sha, expected=C.EXPECTED_DONOR_SELECTION_SHA256)
    if partial_path.exists():
        partial_sha = C.sha256_file(partial_path)
        record("partial_envs_sha256", partial_sha == C.EXPECTED_PARTIAL_ENVS_SHA256,
               got=partial_sha, expected=C.EXPECTED_PARTIAL_ENVS_SHA256)
    else:
        record("partial_envs_sha256", False, error="partial_envs.npz missing")

    if out["failed"]:
        out["verdict"] = "ASSET_BLOCKED"
        return out

    audit = C.json_load(audit_path)
    canon = C.canonical_audit_digest(audit)
    record("support_audit_canonical_sha256", canon == C.EXPECTED_AUDIT_CANONICAL_SHA256,
           got=canon, expected=C.EXPECTED_AUDIT_CANONICAL_SHA256)
    record("support_audit_verdict_pass", audit.get("verdict") == "PASS",
           verdict=audit.get("verdict"))
    record("support_audit_all_gates_pass",
           all(bool(g.get("pass")) for g in audit.get("gates", {}).values()),
           gates={k: bool(v.get("pass")) for k, v in audit.get("gates", {}).items()})

    # ---- donor selection identities (row ids and set composition) ----------
    d = dict(np.load(donor_path))
    content = C.array_content_hashes({k: d[k] for k in audit["inputs"]["cache_content"]})
    for name, expected in audit["inputs"]["cache_content"].items():
        record(f"array_content_sha256_{name}", content[name] == expected,
               got=content[name][:16], expected=expected[:16])

    b0 = np.asarray(d["b0"], dtype=np.int64)
    dp = np.asarray(d["d_part"], dtype=np.int64)
    dc = np.asarray(d["d_control"], dtype=np.int64)
    fp = np.asarray(d["f_part"], dtype=np.int64)
    fc = np.asarray(d["f_control"], dtype=np.int64)
    record("sizes", b0.size == 6647 and dp.size == dc.size == 451
           and fp.size == fc.size == 7098, b0=int(b0.size), pairs=int(dp.size),
           f_part=int(fp.size), f_control=int(fc.size))
    record("f_part_is_b0_plus_d_part",
           np.array_equal(np.sort(np.concatenate([b0, dp])), np.sort(fp)))
    record("f_control_is_b0_plus_d_control",
           np.array_equal(np.sort(np.concatenate([b0, dc])), np.sort(fc)))
    record("b0_disjoint_from_donors",
           np.intersect1d(b0, np.concatenate([dp, dc])).size == 0)
    record("donor_arms_disjoint", np.intersect1d(dp, dc).size == 0)

    # recorded v0 row-id hashes
    for arm, donors, expected in (("PART", dp, C.EXPECTED_D_PART_SHA256),
                                  ("CONTROL", dc, C.EXPECTED_D_CONTROL_SHA256)):
        rec = _load_v0_train(arm)
        record(f"{arm}_v0_base_rows_sha256",
               C.sha256_array(b0) == rec["data"]["base_rows_sha256"] == C.EXPECTED_B0_SHA256,
               got=C.sha256_array(b0)[:16], v0=rec["data"]["base_rows_sha256"][:16])
        record(f"{arm}_v0_donor_rows_sha256",
               C.sha256_array(donors) == rec["data"]["donor_rows_sha256"] == expected,
               got=C.sha256_array(donors)[:16], v0=rec["data"]["donor_rows_sha256"][:16])
        record(f"{arm}_v0_monitor_rows_sha256",
               C.sha256_array(np.asarray(ZS.load_support()[0]["monitor"], dtype=np.int64))
               == rec["data"]["monitor_rows_sha256"] == C.EXPECTED_MONITOR_SHA256,
               v0=rec["data"]["monitor_rows_sha256"][:16])

    # ---- frozen support intervention record --------------------------------
    ratios = audit["ratios"]
    record("median_R_h", float(ratios["median"]) == C.EXPECTED_MEDIAN_RH,
           got=float(ratios["median"]), expected=C.EXPECTED_MEDIAN_RH)
    record("evaluable_keys", int(ratios["n_evaluable"]) == C.EXPECTED_EVALUABLE_KEYS,
           got=int(ratios["n_evaluable"]))
    record("fraction_R_h_gt1",
           abs(float(ratios["fraction_gt1"]) - C.EXPECTED_FRACTION_RH_GT1) < 1e-15,
           got=float(ratios["fraction_gt1"]),
           expected=C.EXPECTED_FRACTION_RH_GT1,
           n_keys_gt1=int(round(float(ratios["fraction_gt1"]) * ratios["n_evaluable"])))
    record("sizes_match_audit",
           all(int(audit["sizes"][k]) == v for k, v in C.EXPECTED_SIZES.items()),
           audit_sizes={k: audit["sizes"][k] for k in C.EXPECTED_SIZES})

    # ---- disjointness from Q/M --------------------------------------------
    sup, _ = ZS.load_support()
    q_target = np.asarray(sup["q_target"], dtype=np.int64)
    q_background = np.asarray(sup["q_background"], dtype=np.int64)
    monitor = np.asarray(sup["monitor"], dtype=np.int64)
    forbidden = np.concatenate([q_target, q_background, monitor])
    record("q_sizes", q_target.size == 350 and q_background.size == 650 and monitor.size == 1000,
           q_target=int(q_target.size), q_background=int(q_background.size), monitor=int(monitor.size))
    record("train_sets_disjoint_from_q_m",
           np.intersect1d(fp, forbidden).size == 0 and np.intersect1d(fc, forbidden).size == 0
           and np.intersect1d(b0, forbidden).size == 0,
           f_part_overlap=int(np.intersect1d(fp, forbidden).size),
           f_control_overlap=int(np.intersect1d(fc, forbidden).size),
           b0_overlap=int(np.intersect1d(b0, forbidden).size))

    # ---- complete-H support recomputed independently ----------------------
    keys = dict(np.load(C.ZCT / "cache" / "keys.npz"))
    for name, rows in (("b0", b0), ("f_part", fp), ("f_control", fc)):
        h = h_support_counts(rows, keys)
        record(f"zero_complete_h_in_{name}", h["n_with_complete_h"] == 0, **h)
    q_h = h_support_counts(q_target, keys)
    record("q_target_h_coverage", q_h["n_with_complete_h"] >= 150,
           n_covered=q_h["n_with_complete_h"], n_total=int(q_target.size))
    record("u_complete_h_support_zero",
           bool(C.json_load(audit_path).get("gates", {}).get("g3_zero_complete_h_support", {}).get("pass")),
           gate=audit["gates"].get("g3_zero_complete_h_support"))

    # ---- labels ------------------------------------------------------------
    C.train_labels()
    sidecar = np.load(C.ANALYSIS / "train_labels.npy")
    record("train_labels_sha256", C.sha256_array(sidecar) == C.EXPECTED_TRAIN_LABELS_SHA256,
           got=C.sha256_array(sidecar)[:16], expected=C.EXPECTED_TRAIN_LABELS_SHA256[:16])

    # ---- SSL identity ------------------------------------------------------
    ssl_path = Path(C.P3_SSL_S0)
    ssl_sha = C.sha256_file(ssl_path) if ssl_path.exists() else None
    v0_ssl = {_load_v0_train(a)["model_info"]["sha256"] for a in ("PART", "CONTROL")}
    record("ssl_checkpoint_identity",
           ssl_sha is not None and ssl_sha == C.EXPECTED_SSL_SHA256 and v0_ssl == {ssl_sha},
           got=ssl_sha, v0=sorted(v0_ssl), expected=C.EXPECTED_SSL_SHA256)

    # ---- initial states ----------------------------------------------------
    norm = D.load_norm()
    init = {}
    for seed in (0, 1):
        model, info = ZT.build_model(norm, seed, torch.device("cpu"))
        init[seed] = {"init_state_sha256": AC.state_hash(model),
                      "ssl_sha256": info["sha256"],
                      "parameters": int(info["parameters"])}
        del model
    record("seed0_initial_state_reproduced",
           init[0]["init_state_sha256"] == C.EXPECTED_INIT_S0,
           got=init[0]["init_state_sha256"], expected=C.EXPECTED_INIT_S0)
    record("seed1_initial_state_expected",
           init[1]["init_state_sha256"] == C.EXPECTED_INIT_S1,
           got=init[1]["init_state_sha256"], expected=C.EXPECTED_INIT_S1)
    record("seed1_initial_state_differs_from_seed0",
           init[1]["init_state_sha256"] != init[0]["init_state_sha256"],
           seed0=init[0]["init_state_sha256"], seed1=init[1]["init_state_sha256"])
    record("parameter_count", all(v["parameters"] == 413505 for v in init.values()),
           parameters={str(k): v["parameters"] for k, v in init.items()})
    out["initial_states"] = init

    # ---- schedule ----------------------------------------------------------
    schedule: dict[str, Any] = {}
    b0_order_sets: dict[int, set[str]] = {}
    for seed in (0, 1):
        arm_sigs = {}
        for arm, donors in (("PART", dp), ("CONTROL", dc)):
            sigs = [batch_signature(ZS.fit_batches(b0, donors, e, seed)) for e in range(1, 601)]
            arm_sigs[arm] = sigs
        sizes_equal = all(a["size_sha256"] == b["size_sha256"]
                          for a, b in zip(arm_sigs["PART"], arm_sigs["CONTROL"]))
        b0_equal = all(a["b0_rows_sha256"] == b["b0_rows_sha256"]
                       for a, b in zip(arm_sigs["PART"], arm_sigs["CONTROL"]))
        b0_set = {s["b0_rows_sha256"] for s in arm_sigs["PART"]}
        b0_order_sets[seed] = b0_set
        schedule[str(seed)] = {
            "n_batches_per_epoch": int(arm_sigs["PART"][0]["n_batches"]),
            "donor_slots_per_epoch": int(arm_sigs["PART"][0]["donor_slots"]),
            "b0_slots_per_epoch": int(arm_sigs["PART"][0]["b0_slots"]),
            "arm_size_signatures_all_equal": bool(sizes_equal),
            "arm_b0_orders_all_equal": bool(b0_equal),
            "distinct_b0_orders": int(len(b0_set)),
            "first_b0_rows_sha256": arm_sigs["PART"][0]["b0_rows_sha256"],
            "last_b0_rows_sha256": arm_sigs["PART"][-1]["b0_rows_sha256"],
            "all_epoch_b0_sha256": hashlib.sha256(
                "".join(s["b0_rows_sha256"] for s in arm_sigs["PART"]).encode()).hexdigest(),
        }
    schedule["cross_seed_b0_order_overlap"] = int(len(b0_order_sets[0] & b0_order_sets[1]))
    record("schedule_batches_per_epoch",
           all(s["n_batches_per_epoch"] == 56 for s in schedule.values() if isinstance(s, dict)),
           **{k: v["n_batches_per_epoch"] for k, v in schedule.items() if isinstance(v, dict)})
    record("schedule_donor_and_b0_slots",
           all(s["donor_slots_per_epoch"] == 451 and s["b0_slots_per_epoch"] == 6647
               for s in schedule.values() if isinstance(s, dict)),
           **{k: {"donor": v["donor_slots_per_epoch"], "b0": v["b0_slots_per_epoch"]}
              for k, v in schedule.items() if isinstance(v, dict)})
    record("schedule_arms_matched",
           all(s["arm_size_signatures_all_equal"] and s["arm_b0_orders_all_equal"]
               for s in schedule.values() if isinstance(s, dict)),
           **{k: {"sizes_equal": v["arm_size_signatures_all_equal"],
                  "b0_equal": v["arm_b0_orders_all_equal"]}
              for k, v in schedule.items() if isinstance(v, dict)})
    record("seed1_distinct_b0_orders", schedule["1"]["distinct_b0_orders"] == 600,
           got=schedule["1"]["distinct_b0_orders"])
    record("seed0_distinct_b0_orders", schedule["0"]["distinct_b0_orders"] == 600,
           got=schedule["0"]["distinct_b0_orders"])
    record("seed1_b0_order_differs_from_seed0",
           schedule["cross_seed_b0_order_overlap"] == 0,
           overlap=int(schedule["cross_seed_b0_order_overlap"]))
    record("seed1_first_b0_order_differs_from_seed0",
           schedule["0"]["first_b0_rows_sha256"] != schedule["1"]["first_b0_rows_sha256"])
    out["schedule"] = schedule

    out["verdict"] = "PASS" if not out["failed"] else "PREFLIGHT_FAILED"
    return out


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    t0 = time.perf_counter()
    result = check_assets()
    result["runtime_seconds"] = float(time.perf_counter() - t0)
    result["git"] = C.git_state()
    out = Path(args.out) if args.out else C.ANALYSIS / "preflight.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    C.json_dump(out, result)
    C.log(f"[preflight] verdict={result['verdict']} failed={result['failed']} "
          f"{result['runtime_seconds']:.1f}s -> {C.repo_rel(out)}")
    if result["verdict"] != "PASS":
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
