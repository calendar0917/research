"""Performance, mechanism and decision analysis for SFD-v0.

Only Valid labels/predictions are used here.  The official Test split is never
constructed or read.  Every number is recomputed from committed artifacts
(``train.json``, ``curve.csv``, ``best.pt`` observations already recorded in
``predictions/valid_best.npz``).
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

import sfd_common as C
import sfd_data as D
import ad_data as AD


# ---------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------


def _unit_metrics(unit: str, hist_y: np.ndarray | None = None) -> dict[str, Any] | None:
    path = C.RUNS / unit.lower() / "train.json"
    if not path.exists():
        return None
    d = C.read_json(path)
    curve = d["curve"]
    best_epoch = int(d["best_valid"]["epoch"])
    best = float(d["best_valid"]["valid_mae"])
    final = float(d["fixed_objects"]["final"]["valid_mae"])
    last20 = float(np.mean([e["valid_mae"] for e in curve[-20:]]))
    pred = np.load(C.RUNS / unit.lower() / "predictions" / "valid_best.npz")
    y = AD.load_cache("valid")["labels"].astype(np.float64) if hist_y is None else hist_y
    ae = np.abs(pred["pred"].astype(np.float64) - y)
    return {
        "unit": unit,
        "parameters": int(d["parameter_count"]),
        "best_valid_mae": best,
        "best_epoch": best_epoch,
        "final_valid_mae": final,
        "last20_valid_mae": last20,
        "best_train_mae_eval": float(d["fixed_objects"]["best"]["train_mae_eval_mode"]),
        "final_train_mae_eval": float(d["fixed_objects"]["final"]["train_mae_eval_mode"]),
        "wall_seconds": float(d["wall_seconds"]),
        "gpu_hours_run_level": d.get("gpu_hours_run_level"),
        "differentiation": d.get("differentiation"),
        "prefix": d.get("prefix"),
        "resume": d.get("resume"),
        "ae": ae,
        "pred": pred["pred"].astype(np.float64),
        "curve": curve,
        "train_json_sha256": C.sha256_file(path),
        "best_pt_sha256": C.sha256_file(C.RUNS / unit.lower() / "best.pt"),
    }


def _history_metrics(y: np.ndarray) -> dict[str, Any]:
    hist_dir = C.DCC / "runs" / "L_s0"
    d = C.read_json(hist_dir / "train.json")
    curve = np.genfromtxt(hist_dir / "curve.csv", delimiter=",", names=True)
    pred = np.load(hist_dir / "predictions" / "valid_best.npz")["pred"].astype(np.float64)
    return {
        "unit": "B-R0 (historical L_s0)",
        "parameters": int(d["parameter_count"]),
        "best_valid_mae": float(d["best_valid"]["valid_mae"]),
        "best_epoch": int(d["best_valid"]["epoch"]),
        "final_valid_mae": float(d["fixed_objects"]["final"]["valid_mae"]),
        "last20_valid_mae": float(np.mean(curve["valid_mae"][-20:])),
        "best_train_mae_eval": float(d["fixed_objects"]["best"]["train_mae_eval_mode"]),
        "final_train_mae_eval": float(d["fixed_objects"]["final"]["train_mae_eval_mode"]),
        "wall_seconds": float(d["wall_seconds"]),
        "gpu_hours_run_level": d.get("gpu_hours"),
        "ae": np.abs(pred - y),
        "pred": pred,
    }


# ---------------------------------------------------------------------------
# paired bootstrap
# ---------------------------------------------------------------------------


def paired_bootstrap(ae_a: np.ndarray, ae_b: np.ndarray, *, n: int = 10000, seed: int = 0,
                     idx: np.ndarray | None = None) -> dict[str, Any]:
    a = np.asarray(ae_a, dtype=np.float64)
    b = np.asarray(ae_b, dtype=np.float64)
    if idx is not None:
        a = a[idx]
        b = b[idx]
    diff = a - b
    rng = np.random.default_rng(int(seed))
    m = len(diff)
    draws = rng.integers(0, m, size=(int(n), m))
    means = diff[draws].mean(axis=1)
    return {
        "n": int(m),
        "mean_diff": float(diff.mean()),
        "ci_low": float(np.percentile(means, 2.5)),
        "ci_high": float(np.percentile(means, 97.5)),
        "bootstrap_n": int(n),
        "seed": int(seed),
        "definition": "mean(|err_A| - |err_B|); negative means A better than B",
    }


def group_bootstrap(ae_a, ae_b, mask, **kw) -> dict[str, Any]:
    idx = np.where(np.asarray(mask, dtype=bool))[0]
    if len(idx) == 0:
        return {"n": 0, "mean_diff": None, "ci_low": None, "ci_high": None}
    return paired_bootstrap(ae_a, ae_b, idx=idx, **kw)


# ---------------------------------------------------------------------------
# mechanism
# ---------------------------------------------------------------------------


def _j2_human(code: int) -> str:
    rest = int(code) // 21
    ehi = int(code) % 21
    elo = rest % 21
    rest //= 21
    centre = rest % 21
    tp = rest // 21
    tlo, thi = tp // 4, tp % 4
    return (f"{C.BOND_LABELS.get(tlo, tlo)}+{C.BOND_LABELS.get(thi, thi)}"
            f" at {C.ATOM_LABELS.get(centre, centre)}"
            f" (ends {C.ATOM_LABELS.get(elo, elo)}/{C.ATOM_LABELS.get(ehi, ehi)})")


def _identity_human(key: tuple) -> str:
    bt, lo, hi, js = key
    parts = [f"{C.BOND_LABELS.get(bt, bt)} bond between {C.ATOM_LABELS.get(lo, lo)}"
             f"/{C.ATOM_LABELS.get(hi, hi)}"]
    if js:
        parts.append("incident junctions: " + "; ".join(_j2_human(c) for c in js))
    else:
        parts.append("no incident junction")
    return " | ".join(parts)


def historical_k2_unseen(train_cache, valid_cache) -> dict[str, Any]:
    """Historical radius-2 content signature (analysis-only comparison)."""
    def k1_k2(cache):
        ap = np.asarray(cache["atom_ptr"], dtype=np.int64)
        bp = np.asarray(cache["bond_ptr"], dtype=np.int64)
        at = np.asarray(cache["atom_type"], dtype=np.int64)
        bi = np.asarray(cache["bond_index"], dtype=np.int64)
        bt = np.asarray(cache["bond_type"], dtype=np.int64)
        n_mol = int(cache["n_molecules"])
        k1_out, k2_out = [], []
        for i in range(n_mol):
            n = int(ap[i + 1] - ap[i])
            adj = [[] for _ in range(n)]
            for k in range(int(bp[i]), int(bp[i + 1])):
                u, v, t = int(bi[k, 0]), int(bi[k, 1]), int(bt[k])
                adj[u].append((v, t))
                adj[v].append((u, t))
            for a in adj:
                a.sort()
            k1 = [(int(at[ap[i] + v]),
                   tuple(sorted((t, int(at[ap[i] + u])) for u, t in adj[v])))
                  for v in range(n)]
            k2 = [(int(at[ap[i] + v]),
                   tuple(sorted((t, k1[u]) for u, t in adj[v])))
                  for v in range(n)]
            k1_out.append(k1)
            k2_out.append(k2)
        return k1_out, k2_out

    _, train_k2 = k1_k2(train_cache)
    _, valid_k2 = k1_k2(valid_cache)
    train_set: set[tuple] = set()
    for mol in train_k2:
        train_set.update(mol)
    frac = np.zeros(int(valid_cache["n_molecules"]), dtype=np.float64)
    flag = np.zeros(int(valid_cache["n_molecules"]), dtype=bool)
    for i, mol in enumerate(valid_k2):
        seen = np.asarray([k in train_set for k in mol], dtype=bool)
        frac[i] = float((~seen).mean()) if len(seen) else 0.0
        flag[i] = bool((~seen).any())
    return {
        "definition": ("k1(v)=(atom_type(v), sorted((bond_type, atom_type(u)))); "
                       "k2(v)=(atom_type(v), sorted((bond_type, k1(u)))); "
                       "unseen molecule = any atom whose k2 is absent from Train"),
        "valid_k2_unseen_flag": flag,
        "valid_k2_unseen_frac": frac,
        "n_valid_unseen_molecules": int(flag.sum()),
    }


def mechanism(qstar: Mapping[str, Any], p: float, train, valid, y_valid: np.ndarray,
              base_metrics, sfd_metrics, ctrl_metrics, config) -> dict[str, Any]:
    train_desc = D.bond_descriptors(train)
    valid_desc = D.bond_descriptors(valid)
    q_train = D.apply_rule(train_desc, qstar)
    q_valid = D.apply_rule(valid_desc, qstar)
    ident_train = D.bond_identity(train_desc)
    ident_valid = D.bond_identity(valid_desc)
    n_id = int(ident_train["n_identities"])
    counts = D.identity_counts(ident_train, n_id, train_desc["bond_mol"])
    key_to_train = ident_train["id_of_key"]
    valid_ids = np.asarray([key_to_train.get(k, -1) for k in ident_valid["keys"]],
                           dtype=np.int64)[ident_valid["ids"]]
    valid_mol_counts = np.where(valid_ids >= 0, counts["mol_counts"][np.maximum(valid_ids, 0)], 0)

    # per-branch Train statistics
    branch = {}
    for name, mask in (("q1", q_train), ("q0", ~q_train)):
        ids = np.unique(ident_train["ids"][mask])
        mols = np.unique(train_desc["bond_mol"][mask])
        branch[name] = {
            "n_bonds": int(mask.sum()),
            "bond_fraction": float(mask.mean()),
            "n_molecules": int(len(mols)),
            "n_identities": int(len(ids)),
            "identities": sorted(_identity_human(ident_train["keys"][i]) for i in ids)[:40],
        }

    # valid novelty groups at molecule level
    bond_ptr = np.asarray(valid["bond_ptr"], dtype=np.int64)
    n_valid_mol = int(valid["n_molecules"])
    any_unseen = np.zeros(n_valid_mol, dtype=bool)
    all_seen = np.ones(n_valid_mol, dtype=bool)
    fully_seen = np.ones(n_valid_mol, dtype=bool)
    n_unseen_bonds = np.zeros(n_valid_mol, dtype=np.int64)
    for i in range(n_valid_mol):
        s, e = int(bond_ptr[i]), int(bond_ptr[i + 1])
        c = valid_mol_counts[s:e]
        any_unseen[i] = bool((c == 0).any())
        all_seen[i] = bool((c > 0).all())
        fully_seen[i] = bool((c >= int(config["mechanism"]["seen_min_molecules"])).all())
        n_unseen_bonds[i] = int((c == 0).sum())
    low_support = all_seen & ~fully_seen
    unseen = any_unseen
    k2 = historical_k2_unseen(train, valid)
    ordinary = y_valid > float(config["mechanism"]["k2_ordinary_y_threshold"])
    k2_unseen_ordinary = k2["valid_k2_unseen_flag"] & ordinary

    groups = {
        "fully_seen": fully_seen,
        "low_support": low_support,
        "unseen_structure_function_seen": unseen,
        "k2_unseen_ordinary": k2_unseen_ordinary,
        "all": np.ones(n_valid_mol, dtype=bool),
    }
    group_rows = {}
    base_ae = base_metrics["ae"]
    sfd_ae = sfd_metrics["ae"]
    for name, mask in groups.items():
        row = {
            "n": int(mask.sum()),
            "definition": {
                "fully_seen": f"every bond identity seen in Train with >= {config['mechanism']['seen_min_molecules']} distinct Train molecules",
                "low_support": f"every identity seen in Train, at least one with 1..{config['mechanism']['seen_min_molecules'] - 1} Train molecules",
                "unseen_structure_function_seen": "at least one bond identity absent from Train; its q* branch was seen in Train",
                "k2_unseen_ordinary": "historical radius-2 k2-unseen flag AND y > -3 (analysis-only label split)",
                "all": "all 1000 Valid molecules",
            }[name],
            "base_mae": None, "sfd_mae": None, "sfd_minus_base": None,
            "ctrl_mae": None, "sfd_minus_ctrl": None,
            "base_minus_sfd": None,
        }
        if mask.sum():
            row["base_mae"] = float(base_ae[mask].mean())
            row["sfd_mae"] = float(sfd_ae[mask].mean())
            row["base_minus_sfd"] = float(row["base_mae"] - row["sfd_mae"])
            row["sfd_minus_base"] = float(-row["base_minus_sfd"])
            row["bootstrap_sfd_minus_base"] = group_bootstrap(base_ae, sfd_ae, mask)
            if ctrl_metrics is not None:
                ctrl_ae = ctrl_metrics["ae"]
                row["ctrl_mae"] = float(ctrl_ae[mask].mean())
                row["sfd_minus_ctrl"] = float(row["sfd_mae"] - row["ctrl_mae"])
                row["bootstrap_sfd_minus_ctrl"] = group_bootstrap(ctrl_ae, sfd_ae, mask)
        group_rows[name] = row

    unseen_bond_mask = valid_ids < 0
    unseen_by_branch = {
        "q1": int((unseen_bond_mask & q_valid).sum()),
        "q0": int((unseen_bond_mask & ~q_valid).sum()),
    }
    seen_by_branch = {
        "q1": int((~unseen_bond_mask & q_valid).sum()),
        "q0": int((~unseen_bond_mask & ~q_valid).sum()),
    }
    return {
        "schema": "sfd/mechanism/v1",
        "rule": {"key": qstar["key"], "family": qstar["family"], "human": qstar["human"],
                 "p": float(p)},
        "identity_definition": {
            "S_b": "(raw centre bond type, unordered raw endpoint atom types, sorted multiset "
                   "of incident real-junction records)",
            "junction_record": "J2 = (sorted raw bond-type pair, raw centre atom type, "
                               "sorted raw non-centre endpoint atom types)",
            "not_the_same_as": ("historical radius-2 atom k2 signature; k2 is an atom-rooted "
                                "nested neighbour content, S_b is a bond-anchored incident "
                                "junction multiset"),
        },
        "train": {
            "n_bond_instances": int(train_desc["n_bonds"]),
            "n_identities": int(ident_train["n_identities"]),
            "branches": branch,
        },
        "valid": {
            "n_bond_instances": int(valid_desc["n_bonds"]),
            "n_identities": int(ident_valid["n_identities"]),
            "n_unseen_identities": int(sum(1 for key in ident_valid["keys"]
                                           if key not in ident_train["id_of_key"])),
            "n_unseen_bond_instances": int(unseen_bond_mask.sum()),
            "unseen_bond_instances_by_branch": unseen_by_branch,
            "seen_bond_instances_by_branch": seen_by_branch,
            "n_molecules_with_unseen": int(unseen.sum()),
            "unseen_bond_count_per_molecule": {
                "mean": float(n_unseen_bonds.mean()),
                "max": int(n_unseen_bonds.max()),
            },
            "identity_bond_support": {
                "n_identities_with_train_bonds_0": int(sum(1 for k in ident_valid["keys"]
                                                           if k not in ident_train["id_of_key"])),
                "n_identities_with_train_bonds_1_4": int(sum(
                    1 for k in ident_valid["keys"]
                    if k in ident_train["id_of_key"]
                    and 1 <= int(counts["bond_counts"][ident_train["id_of_key"][k]]) < int(
                        config["mechanism"]["seen_min_molecules"]))),
            },
        },
        "valid_groups": group_rows,
        "k2_comparison": {
            "definition": k2["definition"],
            "n_valid_unseen_molecules": k2["n_valid_unseen_molecules"],
            "n_valid_unseen_ordinary": int(k2_unseen_ordinary.sum()),
        },
        "note": ("groups are descriptive and pre-declared; no tail sample is removed from any "
                 "primary performance decision"),
    }


# ---------------------------------------------------------------------------
# cases
# ---------------------------------------------------------------------------


def cases(qstar, p, train, valid, y_valid, base_metrics, sfd_metrics, config,
          n_cases: int = 3) -> dict[str, Any]:
    train_desc = D.bond_descriptors(train)
    valid_desc = D.bond_descriptors(valid)
    ident_train = D.bond_identity(train_desc)
    ident_valid = D.bond_identity(valid_desc)
    q_valid = D.apply_rule(valid_desc, qstar)
    bond_ptr = np.asarray(valid["bond_ptr"], dtype=np.int64)
    delta = base_metrics["ae"] - sfd_metrics["ae"]  # positive: SFD better
    unseen_mol = np.zeros(C.N_VALID, dtype=bool)
    for i in range(C.N_VALID):
        s, e = int(bond_ptr[i]), int(bond_ptr[i + 1])
        unseen_mol[i] = any(ident_valid["keys"][ident_valid["ids"][b]]
                            not in ident_train["id_of_key"] for b in range(s, e))
    train_id = ident_train["id_of_key"]
    train_counts = D.identity_counts(ident_train, int(ident_train["n_identities"]),
                                     train_desc["bond_mol"])
    picks = []
    cand = np.where(unseen_mol)[0]
    # candidate 1: largest SFD improvement among molecules with an unseen identity
    order = cand[np.argsort(-delta[cand])]
    if len(order):
        picks.append(("largest SFD gain with an unseen bond identity", int(order[0])))
    # candidate 2: largest SFD improvement among fully seen molecules
    seen_cand = np.where(~unseen_mol)[0]
    order2 = seen_cand[np.argsort(-delta[seen_cand])]
    if len(order2):
        picks.append(("largest SFD gain with only Train-seen identities", int(order2[0])))
    # candidate 3: largest SFD degradation
    order3 = np.argsort(delta)
    picks.append(("largest SFD degradation", int(order3[0])))

    out = []
    for reason, row in picks[:n_cases]:
        s, e = int(bond_ptr[row]), int(bond_ptr[row + 1])
        bonds = []
        for b in range(s, e):
            key = ident_valid["keys"][ident_valid["ids"][b]]
            idx = train_id.get(key, -1)
            bonds.append({
                "bond_slot": int(b - s),
                "q_star": bool(q_valid[b]),
                "identity": _identity_human(key),
                "identity_seen_in_train": bool(idx >= 0),
                "train_molecules": int(train_counts["mol_counts"][idx]) if idx >= 0 else 0,
            })
        out.append({
            "reason": reason,
            "valid_row": int(row),
            "y": float(y_valid[row]),
            "base_abs_error": float(base_metrics["ae"][row]),
            "sfd_abs_error": float(sfd_metrics["ae"][row]),
            "base_minus_sfd_abs_error": float(delta[row]),
            "n_bonds": int(e - s),
            "n_q_star_bonds": int(q_valid[s:e].sum()),
            "n_unseen_identity_bonds": int(sum(1 for b in bonds if not b["identity_seen_in_train"])),
            "bond_environments": bonds[:8],
        })
    return {
        "schema": "sfd/cases/v1",
        "rule": {"key": qstar["key"], "human": qstar["human"]},
        "note": ("only raw atom/bond categories and real incident-junction records are named; "
                 "no interpretation of hidden dimensions is made"),
        "cases": out,
    }


# ---------------------------------------------------------------------------
# decision
# ---------------------------------------------------------------------------


def decide(metrics: Mapping[str, Any], groups: Mapping[str, Any], config: Mapping[str, Any],
           ctrl_available: bool, control_blocker: bool) -> dict[str, Any]:
    t = config["thresholds"]
    base = metrics["BASE"]
    sfd = metrics["SFD"]
    ctrl = metrics.get("CTRL")
    imp_best = base["best_valid_mae"] - sfd["best_valid_mae"]
    imp_final = base["final_valid_mae"] - sfd["final_valid_mae"]
    imp_last20 = base["last20_valid_mae"] - sfd["last20_valid_mae"]
    base_gate = {
        "best_improvement": float(imp_best),
        "final_improvement": float(imp_final),
        "last20_improvement": float(imp_last20),
        "best_at_least_threshold": bool(imp_best >= float(t["best_improvement"])),
        "final_at_least_threshold": bool(imp_final >= float(t["final_improvement"])),
        "last20_at_least_threshold": bool(imp_last20 >= float(t["last20_improvement"])),
    }
    base_gate["run_ctrl"] = bool(base_gate["best_at_least_threshold"]
                                 and base_gate["final_at_least_threshold"]
                                 and base_gate["last20_at_least_threshold"])
    out = {
        "schema": "sfd/decision/v1",
        "thresholds": dict(t),
        "base_gate": base_gate,
        "ctrl_available": bool(ctrl_available),
        "control_blocker": bool(control_blocker),
        "groups": {
            name: {"n": g["n"], "base_minus_sfd": g["base_minus_sfd"]}
            for name, g in groups.items()
        },
    }
    if not base_gate["run_ctrl"]:
        out["decision"] = "NO_MATERIAL_FUNCTION_SPLIT_GAIN"
        out["reason"] = "SFD did not clear the declared BASE improvement gate; CTRL was not run."
        out["ctrl_comparison"] = None
        return out
    if not ctrl_available:
        out["decision"] = "CONTROL_BLOCKER"
        out["reason"] = ("SFD cleared the BASE gate but no eligible matched real-predicate "
                         "control existed (or it was not run); mechanism comparison is blocked.")
        out["ctrl_comparison"] = None
        return out
    vs_ctrl = {
        "best_improvement": float(ctrl["best_valid_mae"] - sfd["best_valid_mae"]),
        "final_improvement": float(ctrl["final_valid_mae"] - sfd["final_valid_mae"]),
        "last20_improvement": float(ctrl["last20_valid_mae"] - sfd["last20_valid_mae"]),
    }
    vs_ctrl["practical_best"] = bool(vs_ctrl["best_improvement"] >= float(t["ctrl_practical_best"]))
    vs_ctrl["same_direction_final"] = bool(vs_ctrl["final_improvement"] > 0.0)
    vs_ctrl["same_direction_last20"] = bool(vs_ctrl["last20_improvement"] > 0.0)
    group_ok = {
        "unseen_structure_function_seen": bool(
            groups["unseen_structure_function_seen"]["base_minus_sfd"] is not None
            and groups["unseen_structure_function_seen"]["base_minus_sfd"] > 0.0),
        "low_support": bool(
            groups["low_support"]["base_minus_sfd"] is not None
            and groups["low_support"]["base_minus_sfd"] > 0.0),
    }
    out["ctrl_comparison"] = vs_ctrl
    out["group_direction"] = group_ok
    if not (vs_ctrl["practical_best"] and vs_ctrl["same_direction_final"]
            and vs_ctrl["same_direction_last20"]):
        out["decision"] = "GENERIC_FUNCTION_SPECIALIZATION_ONLY"
        out["reason"] = ("SFD beat BASE but did not show the declared practical advantage over "
                         "the matched real-predicate CTRL.")
    elif not (group_ok["unseen_structure_function_seen"] and group_ok["low_support"]):
        out["decision"] = "GENERIC_FUNCTION_SPECIALIZATION_ONLY"
        out["reason"] = ("SFD beat CTRL overall but the pre-declared unseen/low-support groups "
                         "did not both improve.")
    else:
        out["decision"] = "PREDICTIVE_STRUCTURAL_DIFFERENTIATION_SIGNAL"
        out["reason"] = ("Single-seed signal: SFD clears the BASE gate, beats CTRL by the "
                         "declared practical margin with final/last20 in the same direction, "
                         "and the unseen/low-support groups improve. Not a validated "
                         "structural-knowledge-transfer claim.")
    return out


# ---------------------------------------------------------------------------
# entry
# ---------------------------------------------------------------------------


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]], fields: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(fields))
        w.writeheader()
        for row in rows:
            w.writerow({k: row.get(k) for k in fields})


def run_all() -> dict[str, Any]:
    config = C.read_json(C.CONFIGS / "experiment.json")
    valid = AD.load_cache("valid")
    y = np.asarray(valid["labels"], dtype=np.float64)
    base = _unit_metrics("BASE", y)
    sfd = _unit_metrics("SFD", y)
    if base is None or sfd is None:
        raise FileNotFoundError("BASE and SFD runs are required for analysis")
    ctrl = _unit_metrics("CTRL", y)
    hist = _history_metrics(y)
    metrics = {"BASE": base, "SFD": sfd}
    if ctrl is not None:
        metrics["CTRL"] = ctrl
    discovery = C.read_json(C.ANALYSIS / "rule_discovery.json")
    qstar = next(r for r in C.read_json(C.ANALYSIS / "ruleset_train_frozen.json")["rules"]
                 if r["key"] == discovery["selected"]["key"])
    p = float(discovery["selected"]["p"])
    train = AD.load_cache("train")
    mech = mechanism(qstar, p, train, valid, y, base, sfd, ctrl, config)
    case_doc = cases(qstar, p, train, valid, y, base, sfd, config)

    # headline table
    rows = []
    for name, m in [("BASE", base), ("SFD", sfd)] + ([("CTRL", ctrl)] if ctrl else []) + \
            [("B-R0 (historical L_s0)", hist)]:
        rows.append({
            "model": name,
            "parameters": m["parameters"],
            "best_valid_mae": m["best_valid_mae"],
            "best_epoch": m["best_epoch"],
            "final_valid_mae": m["final_valid_mae"],
            "last20_valid_mae": m["last20_valid_mae"],
            "best_train_mae_eval": m["best_train_mae_eval"],
            "final_train_mae_eval": m["final_train_mae_eval"],
            "gpu_hours_run_level": m["gpu_hours_run_level"],
        })
    _write_csv(C.ANALYSIS / "main_metrics.csv", rows,
               ["model", "parameters", "best_valid_mae", "best_epoch", "final_valid_mae",
                "last20_valid_mae", "best_train_mae_eval", "final_train_mae_eval",
                "gpu_hours_run_level"])

    boot = {
        "SFD_minus_BASE": paired_bootstrap(base["ae"], sfd["ae"],
                                           n=int(config["bootstrap"]["n"]),
                                           seed=int(config["bootstrap"]["seed"])),
        "SFD_minus_B-R0_historical": paired_bootstrap(hist["ae"], sfd["ae"],
                                                      n=int(config["bootstrap"]["n"]),
                                                      seed=int(config["bootstrap"]["seed"])),
    }
    if ctrl is not None:
        boot["SFD_minus_CTRL"] = paired_bootstrap(ctrl["ae"], sfd["ae"],
                                                  n=int(config["bootstrap"]["n"]),
                                                  seed=int(config["bootstrap"]["seed"]))
    C.write_json(C.ANALYSIS / "bootstrap.json", boot)
    C.write_json(C.ANALYSIS / "mechanism.json", mech)
    C.write_json(C.ANALYSIS / "groups.json", mech["valid_groups"])
    C.write_json(C.ANALYSIS / "cases.json", case_doc)

    # curves
    curve_rows = []
    for name, m in [("BASE", base), ("SFD", sfd)] + ([("CTRL", ctrl)] if ctrl else []):
        for e in m["curve"]:
            curve_rows.append({"model": name, "epoch": e["epoch"],
                               "valid_mae": e["valid_mae"],
                               "online_train_mae": e.get("online_train_mae"),
                               "lr": e.get("lr"),
                               "d_norm": e.get("d_norm")})
    hist_csv = np.genfromtxt(C.DCC / "runs" / "L_s0" / "curve.csv", delimiter=",", names=True)
    for e, v in zip(hist_csv["epoch"], hist_csv["valid_mae"]):
        curve_rows.append({"model": "B-R0 (historical L_s0)", "epoch": int(e),
                           "valid_mae": float(v), "online_train_mae": None,
                           "lr": None, "d_norm": None})
    _write_csv(C.ANALYSIS / "curves.csv", curve_rows,
               ["model", "epoch", "valid_mae", "online_train_mae", "lr", "d_norm"])

    ctrl_available = ctrl is not None
    decision = decide(metrics, mech["valid_groups"], config, ctrl_available,
                      bool(discovery.get("control_blocker", False)))
    C.write_json(C.ANALYSIS / "decision.json", decision)

    cost = {
        "per_unit_gpu_hours_run_level": {k: v["gpu_hours_run_level"] for k, v in metrics.items()},
        "history_gpu_hours_run_level": hist["gpu_hours_run_level"],
        "prefix_gpu_hours": C.read_json(C.RUNS / "prefix_ep60" / "prefix.json")["gpu_hours_run_level"],
        "timing": C.read_json(C.ANALYSIS / "timing.json") if (C.ANALYSIS / "timing.json").exists() else None,
        "sum_run_level_a100_hours": float(
            (C.read_json(C.RUNS / "prefix_ep60" / "prefix.json")["gpu_hours_run_level"] or 0.0)
            + sum((v["gpu_hours_run_level"] or 0.0) for v in metrics.values())),
        "note": "run-level wall seconds; rr job occupancy is recorded separately in REPORT.md",
    }
    C.write_json(C.ANALYSIS / "cost.json", cost)

    summary = {
        "schema": "sfd/summary/v1",
        "round_id": C.ROUND_ID,
        "protocol_id": C.PROTOCOL_ID,
        "created": C.utcnow(),
        "decision": decision["decision"],
        "reason": decision.get("reason"),
        "main_metrics": rows,
        "bootstrap": boot,
        "base_gate": decision["base_gate"],
        "ctrl_comparison": decision.get("ctrl_comparison"),
        "group_direction": decision.get("group_direction"),
        "groups": {k: {"n": v["n"], "base_mae": v["base_mae"], "sfd_mae": v["sfd_mae"],
                       "base_minus_sfd": v["base_minus_sfd"], "ctrl_mae": v["ctrl_mae"],
                       "sfd_minus_ctrl": v["sfd_minus_ctrl"]}
                   for k, v in mech["valid_groups"].items()},
        "cost": cost,
        "reproducibility": {
            "deterministic_algorithms": False,
            "amendment": "AMENDMENT.md A3",
            "prefix_identity": (C.read_json(C.ANALYSIS / "prefix_identity.json")
                                if (C.ANALYSIS / "prefix_identity.json").exists() else None),
            "base_identity": (C.read_json(C.ANALYSIS / "base_identity.json")
                              if (C.ANALYSIS / "base_identity.json").exists() else None),
            "note": ("the historical B-R0 curve is a separate nondeterministic sample; "
                     "BASE is the matched baseline"),
        },
        "mechanism": {
            "rule_key": mech["rule"]["key"],
            "rule_human": mech["rule"]["human"],
            "train_branch_q1_molecules": mech["train"]["branches"]["q1"]["n_molecules"],
            "train_branch_q0_molecules": mech["train"]["branches"]["q0"]["n_molecules"],
            "train_branch_q1_identities": mech["train"]["branches"]["q1"]["n_identities"],
            "train_branch_q0_identities": mech["train"]["branches"]["q0"]["n_identities"],
            "valid_unseen_bond_instances": mech["valid"]["n_unseen_bond_instances"],
            "valid_unseen_molecules": mech["valid"]["n_molecules_with_unseen"],
        },
        "git": C.git_state(),
        "artifacts": {
            "main_metrics_csv": C.sha256_file(C.ANALYSIS / "main_metrics.csv"),
            "bootstrap_json": C.sha256_file(C.ANALYSIS / "bootstrap.json"),
            "mechanism_json": C.sha256_file(C.ANALYSIS / "mechanism.json"),
            "groups_json": C.sha256_file(C.ANALYSIS / "groups.json"),
            "cases_json": C.sha256_file(C.ANALYSIS / "cases.json"),
            "decision_json": C.sha256_file(C.ANALYSIS / "decision.json"),
            "curves_csv": C.sha256_file(C.ANALYSIS / "curves.csv"),
        },
    }
    C.write_json(C.ANALYSIS / "summary.json", summary)
    try:
        _plot(metrics, hist)
    except Exception as exc:  # pragma: no cover - optional artifact
        summary["plot_error"] = repr(exc)
        C.write_json(C.ANALYSIS / "summary.json", summary)
    C.log(f"[analyze] decision={summary['decision']} BASE best={base['best_valid_mae']:.6f} "
          f"SFD best={sfd['best_valid_mae']:.6f} "
          f"improvement={base['best_valid_mae'] - sfd['best_valid_mae']:+.6f}")
    return summary


def _plot(metrics, hist) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    hist_csv = np.genfromtxt(C.DCC / "runs" / "L_s0" / "curve.csv", delimiter=",", names=True)
    ax[0].plot(hist_csv["epoch"], hist_csv["valid_mae"], label="B-R0 historical", color="gray")
    for name in ("BASE", "SFD", "CTRL"):
        if name not in metrics:
            continue
        c = metrics[name]["curve"]
        ax[0].plot([e["epoch"] for e in c], [e["valid_mae"] for e in c], label=name)
    ax[0].axvline(C.PREFIX_EPOCH, color="black", linestyle=":", linewidth=1)
    ax[0].set_xlabel("epoch")
    ax[0].set_ylabel("Valid MAE")
    ax[0].set_title("Valid MAE")
    ax[0].legend()
    for name in ("SFD", "CTRL"):
        if name not in metrics:
            continue
        c = [e for e in metrics[name]["curve"] if e["epoch"] >= C.PREFIX_EPOCH]
        ax[1].plot([e["epoch"] for e in c],
                   [e.get("d_norm") or 0.0 for e in c], label=f"{name} ||D||_F")
    ax[1].set_xlabel("epoch")
    ax[1].set_ylabel("||D||_F")
    ax[1].set_title("Differentiation matrix norm")
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(C.ANALYSIS / "curves.png", dpi=140)
    plt.close(fig)
