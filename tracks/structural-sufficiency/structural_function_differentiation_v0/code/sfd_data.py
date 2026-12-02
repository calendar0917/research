"""Real structural predicates and bond-local structural identities.

Everything here is a deterministic, label-free function of the frozen v1
atom/bond/junction cache.  A predicate is evaluated per **physical bond
instance** and may only use:

* the centre bond's raw bond type;
* the centre bond's unordered raw endpoint atom types;
* whether the centre bond owns a real typed junction of a declared kind;
* a discrete threshold on the number of real incident junctions.

A *real typed junction* is the raw-category record

    (unordered raw bond-type pair, raw centre atom type,
     unordered raw atom types of the two non-centre endpoints)

together with two strictly coarser encodings of the same record.  The
canonical form is invariant under atom renumbering, bond direction and
junction endpoint order.  No label, prediction, error, molecule id, learned
embedding or graph hidden state enters a predicate.

The full *bond-local structural identity* used only for the mechanism
analysis is the centre bond plus the multiset of its incident junction
records:

    (raw bond type, unordered endpoint atom types,
     sorted tuple of incident real-junction records)

i.e. exactly the local construction S_b declared in the protocol, up to
isomorphism.  It is deliberately finer than the historical radius-2 atom
signature; the two are not the same identity definition.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import numpy as np

import sfd_common as C

N_ATOM_TYPES = 21  # observed raw categories 0..20
MAX_JUNCTION_CODE = 1 << 20

#: Declared predicate families.  The order is the report order; it has no
#: effect on the support/canonical-key ranking used to freeze the library.
FAMILIES = (
    "bond_type",
    "endpoint_pair",
    "junction_exists_j1",
    "junction_exists_j2",
    "junction_exists_j3",
    "junction_exists_j3c",
    "junction_count_ge",
)

JUNCTION_FAMILIES = ("junction_exists_j1", "junction_exists_j2",
                     "junction_exists_j3", "junction_exists_j3c")


# ---------------------------------------------------------------------------
# descriptors
# ---------------------------------------------------------------------------


def _mol_offsets(ptr: np.ndarray, counts: np.ndarray) -> np.ndarray:
    return np.repeat(np.asarray(ptr[:-1], dtype=np.int64), np.asarray(counts, dtype=np.int64))


def bond_descriptors(cache: Mapping[str, Any]) -> dict[str, Any]:
    """Per-bond raw categories and incident real-junction incidence tables."""
    ap = np.asarray(cache["atom_ptr"], dtype=np.int64)
    bp = np.asarray(cache["bond_ptr"], dtype=np.int64)
    jp = np.asarray(cache["junc_ptr"], dtype=np.int64)
    at = np.asarray(cache["atom_type"], dtype=np.int64)
    bt = np.asarray(cache["bond_type"], dtype=np.int64)
    bi_local = np.asarray(cache["bond_index"], dtype=np.int64)
    jb_local = np.asarray(cache["junc_bond"], dtype=np.int64)
    ji_local = np.asarray(cache["junc_index"], dtype=np.int64)
    n_mol = int(cache["n_molecules"])
    n_bond = int(bt.shape[0])

    bond_mol = np.repeat(np.arange(n_mol, dtype=np.int64), np.diff(bp).astype(np.int64))
    bond_atom_off = _mol_offsets(ap, np.diff(bp))
    bond_index = bi_local + bond_atom_off[:, None]
    junc_atom_off = _mol_offsets(ap, np.diff(jp))
    junc_bond_off = _mol_offsets(bp, np.diff(jp))
    junc_bond = jb_local + junc_bond_off[:, None]
    junc_index = ji_local + junc_atom_off[:, None]

    eu = at[bond_index[:, 0]]
    ev = at[bond_index[:, 1]]
    ep_lo = np.minimum(eu, ev)
    ep_hi = np.maximum(eu, ev)

    # Junction record: junc_index = (i, j, k) with centre j and bonds
    # (i,j) and (j,k).  junc_bond = (bond(i,j), bond(j,k)).
    centre = at[junc_index[:, 1]]
    far_a = at[junc_index[:, 0]]
    far_b = at[junc_index[:, 2]]
    t1 = bt[junc_bond[:, 0]]
    t2 = bt[junc_bond[:, 1]]
    t_lo = np.minimum(t1, t2)
    t_hi = np.maximum(t1, t2)
    e_lo = np.minimum(far_a, far_b)
    e_hi = np.maximum(far_a, far_b)

    j1 = (t_lo * 4 + t_hi) * N_ATOM_TYPES + centre
    j2 = ((t_lo * 4 + t_hi) * N_ATOM_TYPES + centre) * (N_ATOM_TYPES * N_ATOM_TYPES) \
        + e_lo * N_ATOM_TYPES + e_hi
    if int(j2.max()) >= MAX_JUNCTION_CODE:
        raise RuntimeError("junction code overflow")

    inc_bond = np.concatenate([junc_bond[:, 0], junc_bond[:, 1]])
    inc_bond_kind = np.concatenate([
        np.zeros(junc_bond.shape[0], dtype=np.int8),
        np.ones(junc_bond.shape[0], dtype=np.int8),
    ])
    inc_code = {
        "j1": np.concatenate([j1, j1]),
        "j2": np.concatenate([j2, j2]),
        "j3": np.concatenate([t2, t1]),
        "j3c": np.concatenate([centre * 4 + t2, centre * 4 + t1]),
    }
    n_incident = np.bincount(inc_bond, minlength=n_bond).astype(np.int64)
    return {
        "n_molecules": n_mol,
        "n_bonds": n_bond,
        "bond_mol": bond_mol,
        "bond_type": bt,
        "endpoint_lo": ep_lo,
        "endpoint_hi": ep_hi,
        "n_incident": n_incident,
        "inc_bond": inc_bond,
        "inc_bond_kind": inc_bond_kind,
        "inc_code": inc_code,
        "junction_bond": junc_bond,
        "junction_index": junc_index,
        "junction_centre": centre,
        "junction_type": {
            "j1": j1, "j2": j2,
            "j3": np.concatenate([t2, t1])[: junc_bond.shape[0]],
            "j3c": centre * 4 + t1,
        },
    }


def _empty_masks(n: int) -> np.ndarray:
    return np.zeros(n, dtype=bool)


def _mask_from_incidence(desc: Mapping[str, Any], key: str, code: int) -> np.ndarray:
    inc = desc["inc_code"][key]
    sel = inc == int(code)
    mask = _empty_masks(int(desc["n_bonds"]))
    mask[desc["inc_bond"][sel]] = True
    return mask


# ---------------------------------------------------------------------------
# canonical keys and rule application
# ---------------------------------------------------------------------------


def _atom(a: int) -> str:
    return C.ATOM_LABELS.get(int(a), f"a{int(a)}")


def _bond(t: int) -> str:
    return C.BOND_LABELS.get(int(t), f"t{int(t)}")


def rule_key(family: str, params: Mapping[str, Any]) -> str:
    p = params
    if family == "bond_type":
        return f"bt:{int(p['bond_type'])}"
    if family == "endpoint_pair":
        a, b = int(p["endpoint_lo"]), int(p["endpoint_hi"])
        return f"ep:{a}-{b}"
    if family == "junction_exists_j1":
        return f"jx1:tp{int(p['bond_type_lo'])}-{int(p['bond_type_hi'])}:c{int(p['centre_atom'])}"
    if family == "junction_exists_j2":
        return (f"jx2:tp{int(p['bond_type_lo'])}-{int(p['bond_type_hi'])}"
                f":c{int(p['centre_atom'])}:e{int(p['endpoint_lo'])}-{int(p['endpoint_hi'])}")
    if family == "junction_exists_j3":
        return f"jx3:o{int(p['other_bond_type'])}"
    if family == "junction_exists_j3c":
        return f"jx3c:c{int(p['centre_atom'])}:o{int(p['other_bond_type'])}"
    if family == "junction_count_ge":
        return f"jc:ge{int(p['k'])}"
    raise ValueError(f"unknown family {family!r}")


def rule_human(family: str, params: Mapping[str, Any]) -> str:
    p = params
    if family == "bond_type":
        return f"centre bond is {_bond(p['bond_type'])}"
    if family == "endpoint_pair":
        return f"unordered endpoint atoms are {_atom(p['endpoint_lo'])}/{_atom(p['endpoint_hi'])}"
    if family == "junction_exists_j1":
        return (f"owns a junction with bond types "
                f"{_bond(p['bond_type_lo'])}+{_bond(p['bond_type_hi'])} at centre atom "
                f"{_atom(p['centre_atom'])}")
    if family == "junction_exists_j2":
        return (f"owns a junction with bond types "
                f"{_bond(p['bond_type_lo'])}+{_bond(p['bond_type_hi'])} at centre atom "
                f"{_atom(p['centre_atom'])}, non-centre endpoints "
                f"{_atom(p['endpoint_lo'])}/{_atom(p['endpoint_hi'])}")
    if family == "junction_exists_j3":
        return f"owns a junction whose other bond is {_bond(p['other_bond_type'])}"
    if family == "junction_exists_j3c":
        return (f"owns a junction at centre atom {_atom(p['centre_atom'])} "
                f"whose other bond is {_bond(p['other_bond_type'])}")
    if family == "junction_count_ge":
        return f"number of incident real junctions >= {int(p['k'])}"
    raise ValueError(f"unknown family {family!r}")


def apply_rule(desc: Mapping[str, Any], rule: Mapping[str, Any]) -> np.ndarray:
    family = str(rule["family"])
    p = rule["params"]
    if family == "bond_type":
        return desc["bond_type"] == int(p["bond_type"])
    if family == "endpoint_pair":
        return (desc["endpoint_lo"] == int(p["endpoint_lo"])) & \
               (desc["endpoint_hi"] == int(p["endpoint_hi"]))
    if family == "junction_exists_j1":
        code = (int(p["bond_type_lo"]) * 4 + int(p["bond_type_hi"])) * N_ATOM_TYPES \
            + int(p["centre_atom"])
        return _mask_from_incidence(desc, "j1", code)
    if family == "junction_exists_j2":
        code = ((int(p["bond_type_lo"]) * 4 + int(p["bond_type_hi"])) * N_ATOM_TYPES
                + int(p["centre_atom"])) * (N_ATOM_TYPES * N_ATOM_TYPES) \
            + int(p["endpoint_lo"]) * N_ATOM_TYPES + int(p["endpoint_hi"])
        return _mask_from_incidence(desc, "j2", code)
    if family == "junction_exists_j3":
        return _mask_from_incidence(desc, "j3", int(p["other_bond_type"]))
    if family == "junction_exists_j3c":
        return _mask_from_incidence(desc, "j3c",
                                    int(p["centre_atom"]) * 4 + int(p["other_bond_type"]))
    if family == "junction_count_ge":
        return desc["n_incident"] >= int(p["k"])
    raise ValueError(f"unknown family {family!r}")


# ---------------------------------------------------------------------------
# candidate library
# ---------------------------------------------------------------------------


def _raw_candidates(desc: Mapping[str, Any]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for t in np.unique(desc["bond_type"]):
        p = {"bond_type": int(t)}
        out.append({"family": "bond_type", "params": p})
    eps = np.stack([desc["endpoint_lo"], desc["endpoint_hi"]], 1)
    uniq_ep = np.unique(eps, axis=0)
    for lo, hi in uniq_ep:
        out.append({"family": "endpoint_pair",
                    "params": {"endpoint_lo": int(lo), "endpoint_hi": int(hi)}})
    for key, family in (("j1", "junction_exists_j1"),
                        ("j2", "junction_exists_j2"),
                        ("j3", "junction_exists_j3"),
                        ("j3c", "junction_exists_j3c")):
        for code in np.unique(desc["inc_code"][key]):
            code = int(code)
            if family == "junction_exists_j1":
                centre = code % N_ATOM_TYPES
                tp = code // N_ATOM_TYPES
                lo, hi = tp // 4, tp % 4
                p = {"bond_type_lo": int(lo), "bond_type_hi": int(hi),
                     "centre_atom": int(centre)}
            elif family == "junction_exists_j2":
                rest = code // N_ATOM_TYPES
                e_hi = code % N_ATOM_TYPES
                e_lo = rest % N_ATOM_TYPES
                rest //= N_ATOM_TYPES
                centre = rest % N_ATOM_TYPES
                tp = rest // N_ATOM_TYPES
                lo, hi = tp // 4, tp % 4
                p = {"bond_type_lo": int(lo), "bond_type_hi": int(hi),
                     "centre_atom": int(centre),
                     "endpoint_lo": int(e_lo), "endpoint_hi": int(e_hi)}
            elif family == "junction_exists_j3":
                p = {"other_bond_type": code}
            else:
                p = {"centre_atom": code // 4, "other_bond_type": code % 4}
            out.append({"family": family, "params": p})
    max_k = int(desc["n_incident"].max())
    for k in range(1, max_k + 1):
        out.append({"family": "junction_count_ge", "params": {"k": int(k)}})
    return out


def freeze_library(desc: Mapping[str, Any], *, min_side_frac: float = 0.15,
                   min_side_molecules: int = 500, max_candidates: int = 32) -> dict[str, Any]:
    """Enumerate, de-duplicate, complement-reduce, support-filter and freeze."""
    n_bond = int(desc["n_bonds"])
    bond_mol = desc["bond_mol"]
    raw = _raw_candidates(desc)
    for rule in raw:
        rule["key"] = rule_key(rule["family"], rule["params"])

    # Exact de-duplication: identical bond-level masks keep the lexicographically
    # smaller canonical key (there should be none in practice).
    by_hash: dict[str, dict[str, Any]] = {}
    for rule in sorted(raw, key=lambda r: r["key"]):
        mask = apply_rule(desc, rule)
        h = C.sha256_bytes(np.packbits(mask).tobytes())
        if h in by_hash:
            continue
        rule = dict(rule)
        rule["_mask"] = mask
        rule["_hash"] = h
        by_hash[h] = rule

    # Complement reduction: of {q, 1-q}, keep the rule with the smaller
    # canonical key.  This is label-free and declared before gradients.
    keep: dict[str, dict[str, Any]] = {}
    for h, rule in sorted(by_hash.items(), key=lambda kv: kv[1]["key"]):
        comp = C.sha256_bytes(np.packbits(~rule["_mask"]).tobytes())
        if comp in by_hash:
            other = by_hash[comp]
            chosen = rule if rule["key"] < other["key"] else other
            keep[chosen["_hash"]] = chosen
        else:
            keep[h] = rule

    rows: list[dict[str, Any]] = []
    n_mol = int(desc["n_molecules"])
    for h, rule in keep.items():
        mask = rule["_mask"]
        n_pos = int(mask.sum())
        n_neg = n_bond - n_pos
        pos_frac = n_pos / max(n_bond, 1)
        if min(pos_frac, 1.0 - pos_frac) < float(min_side_frac):
            continue
        mol_pos = np.unique(bond_mol[mask])
        mol_neg = np.unique(bond_mol[~mask])
        if min(len(mol_pos), len(mol_neg)) < int(min_side_molecules):
            continue
        rows.append({
            "family": rule["family"],
            "params": rule["params"],
            "key": rule["key"],
            "human": rule_human(rule["family"], rule["params"]),
            "train": {
                "n_bond_instances": int(n_bond),
                "n_pos_bonds": n_pos,
                "n_neg_bonds": int(n_neg),
                "pos_bond_fraction": float(pos_frac),
                "n_pos_molecules": int(len(mol_pos)),
                "n_neg_molecules": int(len(mol_neg)),
                "mask_sha256": h,
            },
        })

    rows.sort(key=lambda r: (-min(r["train"]["n_pos_molecules"],
                                  r["train"]["n_neg_molecules"]), r["key"]))
    n_after_support = len(rows)
    truncated = n_after_support > int(max_candidates)
    rows = rows[: int(max_candidates)]
    library = {
        "schema": C.SCHEMA_RULESET,
        "round_id": C.ROUND_ID,
        "train_only": True,
        "n_train_molecules": n_mol,
        "n_bond_instances": n_bond,
        "predicate_families": list(FAMILIES),
        "junction_types": {
            "j1": "(unordered raw bond-type pair, raw centre atom type)",
            "j2": "j1 + unordered raw atom types of the two non-centre endpoints",
            "j3": "raw bond type of the junction's partner bond",
            "j3c": "raw centre atom type + raw partner-bond type",
        },
        "atom_labels": {str(k): v for k, v in C.ATOM_LABELS.items()},
        "bond_labels": {str(k): v for k, v in C.BOND_LABELS.items()},
        "filters": {
            "min_side_bond_fraction": float(min_side_frac),
            "min_side_molecules": int(min_side_molecules),
            "dedupe": "identical bond masks keep the smaller canonical key",
            "complement": "of {q, not q} keep the smaller canonical key",
            "ranking": "smaller-side molecule support desc, canonical key asc",
            "max_candidates": int(max_candidates),
        },
        "n_raw": int(len(raw)),
        "n_after_dedupe": int(len(by_hash)),
        "n_after_complement": int(len(keep)),
        "n_after_support": int(n_after_support),
        "truncated_to_max": bool(truncated),
        "rules": rows,
    }
    library["sha256"] = C.sha256_json({k: v for k, v in library.items() if k != "sha256"})
    return library


def library_rules(library: Mapping[str, Any]) -> list[dict[str, Any]]:
    return list(library["rules"])


def verify_library(desc: Mapping[str, Any], library: Mapping[str, Any]) -> dict[str, Any]:
    """Re-apply every rule and compare to the frozen support record."""
    ref = C.sha256_json({k: v for k, v in dict(library).items() if k != "sha256"})
    out = {"rules": len(library["rules"]), "sha256_matches": ref == library["sha256"]}
    bad = []
    for rule in library["rules"]:
        mask = apply_rule(desc, rule)
        h = C.sha256_bytes(np.packbits(mask).tobytes())
        if h != rule["train"]["mask_sha256"] or int(mask.sum()) != rule["train"]["n_pos_bonds"]:
            bad.append(rule["key"])
    out["mismatched_rules"] = bad
    out["ok"] = bool(out["sha256_matches"] and not bad)
    return out


def save_library(path: Path, library: Mapping[str, Any]) -> str:
    C.write_json(path, library)
    return C.sha256_file(path)


def load_library(path: Path) -> dict[str, Any]:
    lib = C.read_json(path)
    ref = C.sha256_json({k: v for k, v in lib.items() if k != "sha256"})
    if ref != lib["sha256"]:
        raise RuntimeError(f"ruleset hash mismatch: {path}")
    return lib


def rule_t(desc: Mapping[str, Any], rule: Mapping[str, Any], p: float,
           norm: float) -> np.ndarray:
    """t_b = (q_b - p) / sqrt(p (1-p)); float32 for the model boundary."""
    q = apply_rule(desc, rule).astype(np.float64)
    return ((q - float(p)) / float(norm)).astype(np.float32)


# ---------------------------------------------------------------------------
# label-blind A/B/C split
# ---------------------------------------------------------------------------


def split_abc(n_molecules: int, seed: int = 20261202) -> dict[str, np.ndarray]:
    """Fixed label-blind molecular partition, ~40/40/20."""
    rng = np.random.default_rng(int(seed))
    perm = rng.permutation(int(n_molecules))
    n_a = int(round(0.4 * n_molecules))
    n_b = int(round(0.4 * n_molecules))
    a = np.sort(perm[:n_a]).astype(np.int64)
    b = np.sort(perm[n_a:n_a + n_b]).astype(np.int64)
    c = np.sort(perm[n_a + n_b:]).astype(np.int64)
    return {"A": a, "B": b, "C": c, "seed": int(seed), "permutation": perm}


def split_abc_summary(split: Mapping[str, Any]) -> dict[str, Any]:
    out = {"seed": int(split["seed"])}
    for name in ("A", "B", "C"):
        idx = np.asarray(split[name])
        out[name] = {
            "n": int(len(idx)),
            "rows_sha256": C.sha256_array(idx.astype(np.float32)),
            "first": int(idx[0]),
            "last": int(idx[-1]),
        }
    return out


# ---------------------------------------------------------------------------
# full bond-local structural identity (mechanism analysis only)
# ---------------------------------------------------------------------------


def bond_identity(desc: Mapping[str, Any]) -> dict[str, Any]:
    """Per-bond identity id and canonical key list for S_b.

    S_b = (raw bond type, unordered endpoint atom types,
           sorted multiset of incident real-junction records).
    The junction record is the J2 canonical type.  A bond with no incident
    junction has an empty multiset.  This is exactly the declared local
    construction, not a radius-k atom signature.
    """
    inc_bond = desc["inc_bond"]
    inc_j2 = desc["inc_code"]["j2"]
    order = np.lexsort((inc_j2, inc_bond))
    b_sorted = inc_bond[order]
    c_sorted = inc_j2[order]
    n_bond = int(desc["n_bonds"])
    starts = np.searchsorted(b_sorted, np.arange(n_bond), side="left")
    ends = np.searchsorted(b_sorted, np.arange(n_bond), side="right")
    bt = desc["bond_type"]
    lo = desc["endpoint_lo"]
    hi = desc["endpoint_hi"]
    key_to_id: dict[tuple, int] = {}
    ids = np.empty(n_bond, dtype=np.int64)
    keys: list[tuple] = []
    for b in range(n_bond):
        js = tuple(int(x) for x in c_sorted[starts[b]:ends[b]])
        key = (int(bt[b]), int(lo[b]), int(hi[b]), js)
        idx = key_to_id.get(key)
        if idx is None:
            idx = len(keys)
            key_to_id[key] = idx
            keys.append(key)
        ids[b] = idx
    return {
        "ids": ids,
        "keys": keys,
        "id_of_key": key_to_id,
        "n_identities": len(keys),
    }


def identity_counts(ident: Mapping[str, Any], n_identities: int,
                    bond_mol: np.ndarray, mask: np.ndarray | None = None) -> dict[str, Any]:
    """Bond instances and distinct molecules per identity (optionally masked)."""
    ids = np.asarray(ident["ids"])
    mol = np.asarray(bond_mol)
    if mask is not None:
        ids = ids[np.asarray(mask)]
        mol = mol[np.asarray(mask)]
    bond_counts = np.bincount(ids, minlength=int(n_identities))
    pairs = np.unique(np.stack([ids, mol], 1), axis=0)
    mol_counts = np.bincount(pairs[:, 0], minlength=int(n_identities))
    return {"bond_counts": bond_counts, "mol_counts": mol_counts}
