"""CPU pre-training verification (must pass before any GPU job).

Checks the frozen assets, the selected structural attempt, the two training sets,
the shared seed-0 supervised initial state, the exact 600-epoch donor-slot
schedule and the row identities that the two arms must share.  No property
evaluation is performed; the label vector is hashed only.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

import cst_common as C
import ad_common as AC
import ad_data as D
import zct_support as ZS

EXPECTED_STEPS = 58
EXPECTED_UPDATES = 34800
EXPECTED_DONOR_SLOTS = 451
EXPECTED_B0_SLOTS = 6930


def _check(checks: dict, name: str, ok: bool, **detail: Any) -> bool:
    checks[name] = {"pass": bool(ok), **detail}
    return bool(ok)


def run(out: Path | None = None) -> dict[str, Any]:
    t0 = time.perf_counter()
    out = Path(out) if out is not None else C.ANALYSIS / "preflight.json"
    checks: dict[str, Any] = {}

    # ---- asset / structural gate records ---------------------------------
    asset_path = C.ANALYSIS / "asset_verification.json"
    feas_path = C.ANALYSIS / "feasibility_attempts.json"
    gates_path = C.ANALYSIS / "selected_gates.json"
    _check(checks, "asset_record_exists", asset_path.exists(), path=C.repo_rel(asset_path))
    _check(checks, "feasibility_record_exists", feas_path.exists(), path=C.repo_rel(feas_path))
    _check(checks, "selected_gates_exist", gates_path.exists(), path=C.repo_rel(gates_path))
    if not all(checks[k]["pass"] for k in ("asset_record_exists", "feasibility_record_exists",
                                           "selected_gates_exist")):
        return _write(out, checks, t0, "ASSET_BLOCKED")

    assets = C.json_load(asset_path)
    feas = C.json_load(feas_path)
    gates = C.json_load(gates_path)
    _check(checks, "assets_all_pass", bool(assets.get("all_pass")),
           failed=assets.get("failed", []))
    _check(checks, "feasibility_verdict_pass", feas.get("verdict") == "PASS",
           verdict=feas.get("verdict"), selected_attempt=feas.get("selected_attempt"))
    _check(checks, "feasibility_attempts_within_budget",
           float(feas["search_seconds"]) <= C.SEARCH_BUDGET_SECONDS,
           search_seconds=feas["search_seconds"], budget=C.SEARCH_BUDGET_SECONDS)
    _check(checks, "selected_all_gates_pass",
           bool(all(g["pass"] for g in gates["gates"].values())),
           n_gates=len(gates["gates"]))
    _check(checks, "feasibility_hash_matches_gates",
           gates["feasibility_sha256"] == C.sha256_file(feas_path),
           recorded=gates["feasibility_sha256"],
           actual=C.sha256_file(feas_path))

    # ---- structural sets --------------------------------------------------
    d = dict(np.load(C.ANALYSIS / "crossed_sets.npz"))
    keys = C.load_keys()
    off2 = np.asarray(keys["mol_k2_off"], dtype=np.int64)
    mol_k2 = np.asarray(keys["mol_k2"], dtype=np.int64)
    hu = set(int(x) for x in d["h_a"].tolist()) | set(int(x) for x in d["h_b"].tolist())
    n = C.EXPECTED["n_train"]
    has_union = np.asarray([bool(set(mol_k2[off2[m]:off2[m + 1]].tolist()) & hu)
                            for m in range(n)], dtype=bool)
    _check(checks, "sets_sha256", C.sha256_file(C.ANALYSIS / "crossed_sets.npz")
           == C.json_load(C.ANALYSIS / "crossed_definitions.json")["sets_npz_sha256"])
    _check(checks, "target_keys_40_40",
           d["h_a"].size == d["h_b"].size == C.N_TARGET_PAIRS
           and len(set(d["h_a"].tolist()) | set(d["h_b"].tolist())) == 2 * C.N_TARGET_PAIRS,
           n_a=int(d["h_a"].size), n_b=int(d["h_b"].size))
    _check(checks, "b0_donors_f_sizes",
           d["b0"].size == EXPECTED_B0_SLOTS and d["d_a"].size == d["d_b"].size == 451
           and d["f_a"].size == d["f_b"].size == EXPECTED_B0_SLOTS + 451,
           b0=int(d["b0"].size), donors=int(d["d_a"].size), f=int(d["f_a"].size))
    _check(checks, "zero_complete_union_support",
           int(has_union[d["b0"]].sum()) == int(has_union[d["f_a"]].sum())
           == int(has_union[d["f_b"]].sum()) == 0,
           b0=int(has_union[d["b0"]].sum()), f_a=int(has_union[d["f_a"]].sum()),
           f_b=int(has_union[d["f_b"]].sum()))
    forbidden = np.concatenate([d["q_a"], d["q_b"], d["q_background"], d["monitor"]])
    _check(checks, "no_overlap_with_q_m",
           np.intersect1d(np.concatenate([d["b0"], d["f_a"], d["f_b"]]), forbidden).size == 0)
    _check(checks, "donors_disjoint_and_paired",
           np.intersect1d(d["d_a"], d["d_b"]).size == 0
           and np.setdiff1d(d["b0"], d["f_a"]).size == 0
           and np.setdiff1d(d["b0"], d["f_b"]).size == 0)
    _check(checks, "query_sizes",
           d["q_a"].size == 280 and d["q_b"].size == 278 and d["q_background"].size == 500,
           q_a=int(d["q_a"].size), q_b=int(d["q_b"].size),
           q_background=int(d["q_background"].size))

    # ---- independent partial-support recomputation ------------------------
    pe = dict(np.load(C.V0_PARTIAL_ENVS))
    mol_ptr = np.asarray(pe["mol_ptr"], dtype=np.int64)
    mol_pid = np.asarray(pe["mol_pid"], dtype=np.int64)
    defs = C.json_load(C.ANALYSIS / "crossed_definitions.json")
    audit = C.json_load(C.ANALYSIS / "support_audit.json")
    npid = int(pe["df_U"].size)

    def df(rows: np.ndarray) -> np.ndarray:
        x = np.zeros(npid, dtype=np.int64)
        for m in rows.tolist():
            x[mol_pid[mol_ptr[m]:mol_ptr[m + 1]]] += 1
        return x

    df_fa, df_fb = df(d["f_a"]), df(d["f_b"])
    ratios = {"A": [], "B": []}
    for side, key_name, ph_name in (("A", "evaluable_A", "P_h_A"), ("B", "evaluable_B", "P_h_B")):
        for h in defs[key_name]:
            pids = defs[ph_name][str(int(h))]
            logs = []
            for p in pids:
                if side == "A":
                    logs.append(math.log((1 + df_fa[p]) / (1 + df_fb[p])))
                else:
                    logs.append(math.log((1 + df_fb[p]) / (1 + df_fa[p])))
            ratios[side].append(float(np.exp(np.mean(logs))))
    med_a, med_b = float(np.median(ratios["A"])), float(np.median(ratios["B"]))
    _check(checks, "intervention_recomputed",
           abs(med_a - audit["gates"]["intervention_strength"]["median_R_A"]) < 1e-12
           and abs(med_b - audit["gates"]["intervention_strength"]["median_R_B"]) < 1e-12
           and med_a >= C.MIN_MEDIAN_R and med_b >= C.MIN_MEDIAN_R,
           median_R_A=med_a, median_R_B=med_b, n_A=len(ratios["A"]), n_B=len(ratios["B"]))

    # ---- model initial state ---------------------------------------------
    norm = D.load_norm()
    norm_hash = C.array_content_hashes({k: np.asarray(v) for k, v in norm.items()
                                        if isinstance(v, np.ndarray)})
    model_a, info_a = C.load_model(norm, C.SEED, torch.device("cpu"))
    model_b, info_b = C.load_model(norm, C.SEED, torch.device("cpu"))
    init_a = AC.state_hash(model_a)
    init_b = AC.state_hash(model_b)
    del model_a, model_b
    _check(checks, "parameter_count",
           int(info_a["parameters"]) == C.EXPECTED["parameter_count"]
           and int(info_b["parameters"]) == C.EXPECTED["parameter_count"],
           got=int(info_a["parameters"]), expected=C.EXPECTED["parameter_count"])
    _check(checks, "ssl_encoder_hash", info_a["sha256"] == info_b["sha256"]
           == C.EXPECTED["ssl_encoder_sha256"], got=info_a["sha256"])
    _check(checks, "initial_state_reproducible_and_historical",
           init_a == init_b == C.EXPECTED["seed0_initial_state_sha256"],
           init_a=init_a, init_b=init_b, expected=C.EXPECTED["seed0_initial_state_sha256"])

    # ---- exact donor-slot schedule ---------------------------------------
    base, da, db = d["b0"], d["d_a"], d["d_b"]
    first_sig = None
    b0_orders: set[str] = set()
    perms: set[str] = set()
    schedule_ok = True
    detail: dict[str, Any] = {}
    for epoch in range(1, 601):
        ba = ZS.fit_batches(base, da, epoch, C.SEED)
        bb = ZS.fit_batches(base, db, epoch, C.SEED)
        _rng = np.random.default_rng([int(C.SEED), int(epoch), 7])
        _rng.permutation(len(base))
        perm = _rng.permutation(len(da))
        ok = (len(ba) == len(bb) == EXPECTED_STEPS
              and all(len(x[0]) == len(y[0]) and len(x[1]) == len(y[1]) and
                      np.array_equal(x[0], y[0]) for x, y in zip(ba, bb))
              and all(np.array_equal(x[1], da[perm][off:off + len(x[1])])
                      and np.array_equal(y[1], db[perm][off:off + len(y[1])])
                      for x, y, off in _with_offsets(ba, bb)))
        if not ok:
            schedule_ok = False
            detail["first_failing_epoch"] = epoch
            break
        b0_orders.add(C.sha256_array(np.concatenate([x[0] for x in ba])))
        perms.add(C.sha256_array(perm))
        if first_sig is None:
            first_sig = {
                "n_batches": len(ba),
                "b0_slots": int(sum(len(x[0]) for x in ba)),
                "donor_slots": int(sum(len(x[1]) for x in ba)),
                "b0_rows_sha256": C.sha256_array(np.concatenate([x[0] for x in ba])),
                "donor_perm_sha256": C.sha256_array(perm),
            }
    _check(checks, "schedule_600_epochs",
           schedule_ok and len(b0_orders) == 600 and len(perms) == 600
           and first_sig is not None,
           distinct_b0_orders=len(b0_orders), distinct_perms=len(perms), **detail)
    _check(checks, "schedule_steps_updates_slots",
           first_sig is not None and first_sig["n_batches"] == EXPECTED_STEPS
           and first_sig["b0_slots"] == EXPECTED_B0_SLOTS
           and first_sig["donor_slots"] == EXPECTED_DONOR_SLOTS
           and EXPECTED_STEPS * 600 == EXPECTED_UPDATES,
           steps=EXPECTED_STEPS, updates=EXPECTED_UPDATES,
           b0_slots=first_sig["b0_slots"] if first_sig else None,
           donor_slots=first_sig["donor_slots"] if first_sig else None)

    out_payload = {
        "schema": "cst-v0-preflight-v1",
        "created_utc": C.utcnow(),
        "round": C.ROUND_ID,
        "seed": int(C.SEED),
        "verdict": None,
        "checks": checks,
        "initial_states": {
            "0": {"init_state_sha256": init_a, "historical_expected": C.EXPECTED["seed0_initial_state_sha256"]}},
        "model": {"parameter_count": int(info_a["parameters"]),
                  "ssl_encoder": C.repo_rel(C.AC.P3_SSL_S0),
                  "ssl_encoder_sha256": info_a["sha256"]},
        "normalization_hashes": norm_hash,
        "schedule": {
            "0": {
                "steps_per_epoch": EXPECTED_STEPS,
                "updates": EXPECTED_UPDATES,
                "b0_slots": EXPECTED_B0_SLOTS,
                "donor_slots": EXPECTED_DONOR_SLOTS,
                "first_b0_rows_sha256": first_sig["b0_rows_sha256"] if first_sig else None,
                "first_donor_perm_sha256": first_sig["donor_perm_sha256"] if first_sig else None,
                "distinct_b0_orders": len(b0_orders),
                "distinct_donor_perms": len(perms),
            }
        },
        "inputs": {
            "feasibility_sha256": C.sha256_file(feas_path),
            "selected_gates_sha256": C.sha256_file(gates_path),
            "asset_verification_sha256": C.sha256_file(asset_path),
            "crossed_sets_sha256": C.sha256_file(C.ANALYSIS / "crossed_sets.npz"),
        },
        "runtime_seconds": float(time.perf_counter() - t0),
        "environment": C.env_state(),
        "git": C.git_state(),
    }
    return _finish(out, out_payload)


def _with_offsets(ba, bb):
    off = 0
    for x, y in zip(ba, bb):
        yield x, y, off
        off += len(x[1])


def _finish(out: Path, payload: dict[str, Any]) -> dict[str, Any]:
    payload["verdict"] = "PASS" if all(v["pass"] for v in payload["checks"].values()) else "PREFLIGHT_FAILED"
    C.json_dump(out, payload)
    C.log(f"[preflight] verdict={payload['verdict']} "
          f"failed={[k for k,v in payload['checks'].items() if not v['pass']]} "
          f"{payload['runtime_seconds']:.1f}s")
    return payload


def _write(out: Path, checks: dict[str, Any], t0: float, verdict: str) -> dict[str, Any]:
    payload = {"schema": "cst-v0-preflight-v1", "created_utc": C.utcnow(),
               "round": C.ROUND_ID, "checks": checks, "verdict": verdict,
               "runtime_seconds": float(time.perf_counter() - t0),
               "environment": C.env_state(), "git": C.git_state()}
    return _finish(out, payload)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    run(Path(args.out) if args.out else None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
