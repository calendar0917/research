"""PCQM crossed-function panel: label-free structural freeze, then graphs+labels.

Stage 1 (``prepare_panel``) reads only structure/universe/identity tables and
writes ``analysis/panel_freeze.json`` + ``data/panel_manifest.csv`` *before* any
label is touched.  Stage 2 (``attach_panel_labels``) reads the frozen manifest,
checks every row id against the Train-1M allowlist, attaches the real label and
rebuilds the exact SFEC C/S fragment graphs from the original SMILES.
"""

from __future__ import annotations

import json
from typing import Any, Iterable, Sequence

import numpy as np
import pyarrow.parquet as pq
from rdkit import Chem

import osfi_common as C
import osfi_cut as K
import osfi_data as D
import osfi_graph as G

SPLITS = (("fit", 0, 70), ("monitor", 70, 85), ("check", 85, 100))


# ------------------------------------------------------------------- stage one
def load_tables() -> dict[str, Any]:
    z = np.load(f"{C.SFEC}.npz")
    u = np.load(f"{C.SFEC}.universe.npz")
    s_tab = pq.read_table(f"{C.SFEC}.S.parquet")
    c_tab = pq.read_table(f"{C.SFEC}.C.parquet", columns=["C_id", "C_key", "q_id", "nC", "scaffold_id"])
    S = {name: s_tab[name].to_numpy(zero_copy_only=False) for name in s_tab.column_names}
    Cc = {name: c_tab[name].to_numpy(zero_copy_only=False) for name in c_tab.column_names}
    return {"cells": {k: np.asarray(z[k]) for k in z.files},
            "universe": {k: np.asarray(u[k]) for k in u.files},
            "S": S, "C": Cc}


def panel_split_of(c_key: str) -> str:
    h = C.hash_mod(C.SALTS["context_split"] + c_key, 100)
    for name, lo, hi in SPLITS:
        if lo <= h < hi:
            return name
    raise RuntimeError("split hash outside [0,100)")


def _popcount(x: np.ndarray) -> np.ndarray:
    try:
        return np.bitwise_count(x)          # numpy >= 2.0
    except AttributeError:                  # pragma: no cover
        view = np.ascontiguousarray(x).view(np.uint8).reshape(-1, 8)
        return np.unpackbits(view, axis=1).sum(1)


def prepare_panel(max_contexts: int = 3072, max_nonref: int = 4, k_ref: int = 3) -> dict[str, Any]:
    """Label-free structural panel freeze.  Reads no target value at all."""
    C.ensure_dirs()
    tab = load_tables()
    cells, uni, S, Cc = tab["cells"], tab["universe"], tab["S"], tab["C"]
    n_s = len(S["S_id"])
    s_key = [str(v) for v in S["S_key"]]
    c_key = [str(v) for v in Cc["C_key"]]
    q_id = np.asarray(Cc["q_id"], dtype=np.int64)
    primary = np.asarray(uni["primary"], dtype=bool)
    rank = np.asarray(uni["rank"], dtype=np.int64)

    eligible = (np.asarray(uni["train_mask"], dtype=bool)
                & primary[np.asarray(cells["S_id"], dtype=np.int64)]
                & (np.asarray(cells["bond_type"]) == C.CUT["single_bond_code"]))
    idx = np.flatnonzero(eligible)
    cid = np.asarray(cells["C_id"], dtype=np.int64)[idx]
    sid = np.asarray(cells["S_id"], dtype=np.int64)[idx]
    bt = np.asarray(cells["bond_type"], dtype=np.int64)[idx]
    rid = np.asarray(cells["row_id"], dtype=np.int64)[idx]
    mid = np.asarray(cells["mol_id"], dtype=np.int64)[idx]
    key = (cid * n_s + sid) * 8 + bt
    order = np.argsort(key, kind="stable")
    key_s, mid_s, rid_s = key[order], mid[order], rid[order]
    starts = np.flatnonzero(np.r_[True, key_s[1:] != key_s[:-1]])
    ends = np.r_[starts[1:], len(key_s)]
    # one row per (C,S,bond); the row count equals the distinct-molecule count
    # because a molecule contributes at most one row per exact cut cell.
    counts_mol = ends - starts
    dup = counts_mol != 1
    uniq = ~dup
    cell_key = key_s[starts][uniq]
    cell_gid = rid_s[starts][uniq]
    cell_C = (cell_key // (n_s * 8)).astype(np.int64)
    rem = cell_key % (n_s * 8)
    cell_S = (rem // 8).astype(np.int64)
    cell_b = (rem % 8).astype(np.int64)
    cell_bit = np.left_shift(np.uint64(1), rank[cell_S].astype(np.uint64))
    ctx_ids = np.unique(cell_C)
    ctx_pos = {int(c): i for i, c in enumerate(ctx_ids.tolist())}
    cell_ctx = np.asarray([ctx_pos[int(c)] for c in cell_C.tolist()], dtype=np.int64)
    ctx_mask = np.zeros(len(ctx_ids), dtype=np.uint64)
    np.bitwise_or.at(ctx_mask, cell_ctx, cell_bit)
    ctx_split = np.asarray([panel_split_of(c_key[int(c)]) for c in ctx_ids.tolist()])
    ctx_cells: list[list[int]] = [[] for _ in range(len(ctx_ids))]
    for j, c in enumerate(cell_ctx.tolist()):
        ctx_cells[c].append(j)

    # ---- reference selection: structure support only, Fit contexts only
    fit_ctx = np.flatnonzero(ctx_split == "fit")
    mas_fit = ctx_mask[fit_ctx]
    primary_ids = [int(i) for i in np.flatnonzero(primary).tolist()]
    mol_df = {}
    for sid_ in primary_ids:
        m = cell_S == sid_
        mol_df[sid_] = int(len(np.unique(cell_gid[m])))
    refs: list[int] = []
    ref_mask = np.uint64(0)
    ref_log: list[dict[str, Any]] = []
    for step in range(k_ref + 1):
        best = None
        for sid_ in primary_ids:
            if sid_ in refs:
                continue
            trial = ref_mask | (np.uint64(1) << np.uint64(rank[sid_]))
            has = (mas_fit & trial) == trial
            extra = _popcount(mas_fit & ~trial) >= 2
            n_ok = int((has & extra).sum())
            rec = (n_ok, mol_df[sid_], [-ord(ch) for ch in s_key[sid_]][:0], s_key[sid_], sid_)
            if best is None or rec > best:
                best = rec
        if best is None:
            break
        refs.append(int(best[-1]))
        ref_mask |= np.uint64(1) << np.uint64(rank[best[-1]])
        ref_log.append({"step": step, "S_id": int(best[-1]), "S_key": s_key[int(best[-1])],
                        "fit_eligible_contexts": int(best[0]),
                        "fit_molecule_document_frequency": int(best[1])})
    if len(refs) != k_ref + 1:
        raise RuntimeError(f"reference selection produced {len(refs)} references")
    ref_set = set(refs)
    nonref_types = [int(i) for i in primary_ids if int(i) not in ref_set]

    # ---- contexts that carry every reference plus >= 2 other types
    has_ref = (ctx_mask & ref_mask) == ref_mask
    extra_ok = _popcount(ctx_mask & ~ref_mask) >= 2
    cand_ctx = np.flatnonzero(has_ref & extra_ok)
    ctx_order = np.asarray([int(C.sha256_text(C.SALTS["panel_order"] + c_key[int(ctx_ids[c])])[:16], 16)
                            for c in cand_ctx.tolist()], dtype=np.uint64)
    cand_ctx = cand_ctx[np.argsort(ctx_order, kind="stable")]

    def cell_hash(j: int) -> str:
        return C.sha256_text(f"{C.SALTS['cell_pick']}{c_key[int(cell_C[j])]}|{s_key[int(cell_S[j])]}|{int(cell_b[j])}")

    accepted: list[int] = []
    used_ids: set[int] = set()
    selected_cells: dict[int, list[int]] = {}
    rejected: list[dict[str, Any]] = []
    for ci in cand_ctx.tolist():
        js = ctx_cells[ci]
        keep_ref = [j for j in js if int(cell_S[j]) in ref_set]
        nonref = [j for j in js if int(cell_S[j]) not in ref_set]
        nonref.sort(key=lambda j: (cell_hash(j), int(cell_S[j])))
        pick = keep_ref + nonref[:max_nonref]
        ids = [int(cell_gid[j]) for j in pick]
        if len(set(ids)) != len(ids):
            rejected.append({"context": int(ctx_ids[ci]), "reason": "internal_identity_duplicate"})
            continue
        if used_ids & set(ids):
            rejected.append({"context": int(ctx_ids[ci]), "reason": "identity_overlap_across_contexts"})
            continue
        used_ids |= set(ids)
        selected_cells[int(ctx_ids[ci])] = sorted(pick)
        accepted.append(int(ci))
        if len(accepted) >= max_contexts:
            break

    acc = np.asarray(accepted, dtype=np.int64)
    acc_splits = ctx_split[acc]
    manifest: list[dict[str, Any]] = []
    for ci in accepted:
        ctx = int(ctx_ids[ci])
        for j in selected_cells[ctx]:
            manifest.append({
                "context_id": ctx, "context_key": c_key[ctx], "split": panel_split_of(c_key[ctx]),
                "S_id": int(cell_S[j]), "S_key": s_key[int(cell_S[j])],
                "bond_code": int(cell_b[j]), "row_id": int(cell_gid[j]),
                "is_reference": bool(int(cell_S[j]) in ref_set),
                "reference_index": (refs.index(int(cell_S[j])) if int(cell_S[j]) in ref_set else -1),
                "q_id": int(q_id[ctx]) if ctx < len(q_id) else -1,
                "n_C": int(Cc["nC"][ctx]),
            })

    # ---- support audit (structure only)
    def ctx_support(split: str) -> dict[str, Any]:
        ci = acc[acc_splits == split]
        cnt: dict[int, int] = {}
        for i in ci.tolist():
            for s_ in set(int(x) for x in cell_S[ctx_cells[i]].tolist()):
                if s_ in nonref_types:
                    cnt[s_] = cnt.get(s_, 0) + 1
        return {"n_contexts": int(len(ci)),
                "nonref_type_context_counts": {str(k): v for k, v in sorted(cnt.items())}}

    fit_seen_s = {int(s_) for j in np.flatnonzero(np.isin(cell_ctx, acc[acc_splits == "fit"]))
                  for s_ in [int(cell_S[j])]}
    fit_seen_q = {int(q_id[int(cell_C[j])]) for j in np.flatnonzero(np.isin(cell_ctx, acc[acc_splits == "fit"]))}
    fit_seen_pairs = {(int(cell_S[j]), int(q_id[int(cell_C[j])]))
                      for j in np.flatnonzero(np.isin(cell_ctx, acc[acc_splits == "fit"]))}
    natural_unseen_S = [r for r in manifest if r["split"] != "fit" and r["S_id"] not in fit_seen_s
                        and not r["is_reference"]]
    natural_unseen_combo = [r for r in manifest if r["split"] != "fit" and not r["is_reference"]
                            and r["S_id"] in fit_seen_s and r["q_id"] in fit_seen_q
                            and (r["S_id"], r["q_id"]) not in fit_seen_pairs]
    sup = ctx_support("fit")
    sup_mon = ctx_support("monitor")
    sup_chk = ctx_support("check")
    gates = {
        "fit_contexts": {"value": int((acc_splits == "fit").sum()), "threshold": 512,
                         "pass": bool((acc_splits == "fit").sum() >= 512)},
        "monitor_contexts": {"value": int((acc_splits == "monitor").sum()), "threshold": 128,
                             "pass": bool((acc_splits == "monitor").sum() >= 128)},
        "check_contexts": {"value": int((acc_splits == "check").sum()), "threshold": 128,
                           "pass": bool((acc_splits == "check").sum() >= 128)},
        "nonref_types": {"value": int(len(nonref_types)), "threshold": 8,
                         "pass": bool(len(nonref_types) >= 8)},
        "fit_supported_nonref_types": {
            "value": int(sum(1 for v in sup["nonref_type_context_counts"].values() if v >= 20)),
            "threshold": 8,
            "pass": bool(sum(1 for v in sup["nonref_type_context_counts"].values() if v >= 20) >= 8)},
        "check_supported_nonref_types": {
            "value": int(sum(1 for v in sup_chk["nonref_type_context_counts"].values() if v >= 10)),
            "threshold": 8,
            "pass": bool(sum(1 for v in sup_chk["nonref_type_context_counts"].values() if v >= 10) >= 8)},
        "identity_disjoint": {"value": int(len(used_ids)), "expected": int(len(manifest)),
                              "pass": bool(len(used_ids) == len(manifest))},
    }
    if not all(g["pass"] for g in gates.values()):
        if k_ref > 2:
            fb = prepare_panel(max_contexts=max_contexts, max_nonref=max_nonref, k_ref=2)
            fb["fallback"] = "K=2 (three references) because the K=3 support gate failed"
            fb["k3_attempt"] = {
                "gates": gates, "reference_log": ref_log,
                "nonref_types": int(len(nonref_types)),
                "reason": "fewer than the required number of crossed contexts with four references plus two other types",
            }
            C.write_json(C.ANALYSIS / "panel_freeze.json",
                         {k: v for k, v in fb.items() if k != "manifest"})
            return fb
        C.write_json(C.ANALYSIS / "panel_freeze.json",
                     {"status": "INSUFFICIENT_CROSSED_FUNCTION_SUPPORT",
                      "gates": gates, "reference_log": ref_log, "k_ref": int(k_ref)})
        return {"status": "INSUFFICIENT_CROSSED_FUNCTION_SUPPORT", "gates": gates,
                "reference_log": ref_log, "k_ref": k_ref}

    freeze = {
        "status": "FROZEN_BEFORE_LABELS",
        "policy": {
            "source": str(C.SFEC),
            "single_bond_code": int(C.CUT["single_bond_code"]),
            "unique_exact_cell": "exactly one distinct full-molecule identity per (C,S,bond)",
            "context_split": "sha256('osfi-v0/context-split|'+C_key)%100 -> fit<70, monitor<85, check",
            "panel_order": "sha256('osfi-v0/panel-order|'+C_key) ascending, greedy identity-disjoint",
            "cell_pick": "sha256('osfi-v0/cell-pick|'+C_key+'|'+S_key+'|'+bond) ascending",
            "max_contexts": int(max_contexts),
            "max_non_reference_cells": int(max_nonref),
            "references": "greedy structural coverage over Fit contexts; ties by Fit molecule DF, then canonical key",
        },
        "k_ref": int(k_ref), "k_ref_final": int(k_ref),
        "reference_S_ids": refs,
        "reference_S_keys": [s_key[s_] for s_ in refs],
        "reference_selection_log": ref_log,
        "n_nonref_types": int(len(nonref_types)),
        "nonref_type_S_ids": [int(x) for x in nonref_types],
        "gates": gates,
        "support": {"fit": sup, "monitor": sup_mon, "check": sup_chk},
        "subset_support": {
            "non_reference_cells": int(sum(1 for r in manifest if not r["is_reference"])),
            "fit_seen_S_cells": int(sum(1 for r in manifest if not r["is_reference"] and r["S_id"] in fit_seen_s)),
            "fit_unseen_S_cells": int(len(natural_unseen_S)),
            "fit_unseen_S_contexts": int(len({r["context_id"] for r in natural_unseen_S})),
            "natural_unseen_combo_cells": int(len(natural_unseen_combo)),
            "natural_unseen_combo_contexts": int(len({r["context_id"] for r in natural_unseen_combo})),
        },
        "contexts_accepted": int(len(accepted)),
        "contexts_rejected": int(len(rejected)),
        "rejection_reason_counts": {r: sum(1 for x in rejected if x["reason"] == r)
                                    for r in sorted({x["reason"] for x in rejected})},
        "rejection_examples": rejected[:50],
        "n_selected_molecules": int(len(manifest)),
        "accepted_contexts_by_split": {s: int((acc_splits == s).sum()) for s, _, _ in SPLITS},
        "manifest_columns": ["context_id", "context_key", "split", "S_id", "S_key", "bond_code",
                             "row_id", "is_reference", "reference_index", "q_id", "n_C"],
        "manifest_sha256": None,
        "labels_read": False,
    }
    C.write_csv(C.DATA / "panel_manifest.csv", manifest, freeze["manifest_columns"])
    freeze["manifest_sha256"] = C.sha256_file(C.DATA / "panel_manifest.csv")
    C.write_json(C.ANALYSIS / "panel_freeze.json", freeze)
    freeze["manifest"] = manifest
    return freeze


# ------------------------------------------------------------------- stage two
def load_gid_positions() -> tuple[np.ndarray, dict[int, int]]:
    gids = np.load(C.PCQM_GIDS)
    allow = set(int(g) for g in gids.tolist())
    pos = {int(g): i for i, g in enumerate(gids.tolist())}
    return gids, pos


def read_smiles_for(gids: Sequence[int], pos: dict[int, int]) -> dict[int, str]:
    want = {int(g): int(pos[int(g)]) for g in gids}
    need = set(want.values())
    top = max(need)
    out: dict[int, str] = {}
    with C.PCQM_SMILES.open(encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            if i > top:
                break
            if i in need:
                out[i] = json.loads(line)
    return {g: out[p] for g, p in want.items()}


def attach_panel_labels(freeze: dict[str, Any] | None = None) -> dict[str, Any]:
    """Attach real labels and exact SFEC fragment graphs (no model, no oracle)."""
    freeze = freeze or C.read_json(C.ANALYSIS / "panel_freeze.json")
    if freeze.get("status") != "FROZEN_BEFORE_LABELS":
        raise RuntimeError("panel freeze is not in the expected state")
    if C.sha256_file(C.DATA / "panel_manifest.csv") != freeze["manifest_sha256"]:
        raise RuntimeError("panel manifest does not match the frozen hash")
    manifest = C.read_csv_rows(C.DATA / "panel_manifest.csv")
    for r in manifest:
        r["row_id"] = int(r["row_id"]); r["S_id"] = int(r["S_id"]); r["context_id"] = int(r["context_id"])
        r["bond_code"] = int(r["bond_code"]); r["q_id"] = int(r["q_id"]); r["n_C"] = int(r["n_C"])
        r["is_reference"] = r["is_reference"] == "True"
        r["reference_index"] = int(r["reference_index"])
    gids, pos = load_gid_positions()
    allow = set(int(g) for g in gids.tolist())
    rows = [int(r["row_id"]) for r in manifest]
    outside = [g for g in rows if g not in allow]
    labels_all = np.load(C.SFEC_LABELS, mmap_mode="r")
    labels = np.asarray(labels_all[np.asarray(rows, dtype=np.int64)], dtype=np.float64)
    bad = np.flatnonzero(~np.isfinite(labels))
    refs = [int(s) for s in freeze["reference_S_ids"]]
    s_key_of = {}
    smi = read_smiles_for(sorted(set(rows)), pos)
    # feature vocabulary from Fit only
    train_rows = sorted({int(r["row_id"]) for r in manifest if r["split"] == "fit"})
    atoms, charges, hs, bonds = [], [], [], []
    parsed: dict[int, Chem.Mol] = {}
    for g in train_rows:
        mol = Chem.MolFromSmiles(smi[g])
        parsed[g] = mol
        for a in mol.GetAtoms():
            atoms.append(int(a.GetAtomicNum()))
            charges.append(D.clamp_bucket(int(a.GetFormalCharge()), -3, 3))
            hs.append(D.clamp_bucket(int(a.GetTotalNumHs()), 0, 4))
        for b in mol.GetBonds():
            bonds.append(K.BOND_CODES.get(b.GetBondType(), 5))
    vocab = D.build_vocab(atoms, charges, hs, bonds, with_charge=True)
    spec = D.spec_of(vocab)

    samples: list[dict[str, Any]] = []
    recs: list[dict[str, Any]] = []
    n_missing_cut = 0
    for r in manifest:
        g = int(r["row_id"])
        if g not in parsed:
            mol = Chem.MolFromSmiles(smi[g])
            if mol is None:
                raise RuntimeError(f"PCQM SMILES {g} failed to parse")
            parsed[g] = mol
        mol = parsed[g]
        cuts = K.rdkit_cuts(mol, max_s=C.CUT["max_small_side_atoms"],
                            min_c=C.CUT["min_context_atoms"],
                            ratio=C.CUT["min_context_to_small_ratio"])
        want = (str(r["context_key"]), str(r["S_key"]), int(r["bond_code"]))
        match = [c for c in cuts if c["C_key"] == want[0] and c["S_key"] == want[1]
                 and int(c["bond_code"]) == want[2]]
        g_full = D.full_graph_rdkit(mol, vocab)
        if not match:
            n_missing_cut += 1
            recs.append({"context_id": r["context_id"], "row_id": g, "S_id": r["S_id"],
                         "status": "fragment_key_not_recovered"})
            samples.append({"row": g, "context": int(r["context_id"]), "S_id": int(r["S_id"]),
                            "full": g_full, "C": None, "S": None})
            continue
        ch = K.select_unique(match, C.SALTS["cut"] + "panel|")
        chk = K.verify_reassembly_mol(mol, ch)
        g_c = D.fragment_graph_rdkit(ch["C_mol"], ch["C_root"], ch["C_dummy"], vocab)
        g_s = D.fragment_graph_rdkit(ch["S_mol"], ch["S_root"], ch["S_dummy"], vocab)
        recs.append({"context_id": r["context_id"], "row_id": g, "S_id": r["S_id"],
                     "status": "ok" if chk["ok"] else "reassembly_failed",
                     "cut_sha256": ch["cut_sha256"]})
        samples.append({"row": g, "context": int(r["context_id"]), "S_id": int(r["S_id"]),
                        "full": g_full, "C": g_c, "S": g_s})
    # labels in manifest order
    for i, s in enumerate(samples):
        s["label"] = float(labels[i])
        s["split"] = str(manifest[i]["split"])
        s["is_reference"] = bool(manifest[i]["is_reference"])
        s["reference_index"] = int(manifest[i]["reference_index"])
        s["context_key"] = str(manifest[i]["context_key"])
        s["S_key"] = str(manifest[i]["S_key"])
        s["q_id"] = int(manifest[i]["q_id"])
    ok_mask = np.asarray([s["C"] is not None for s in samples])
    out = {
        "dataset": "pcqm_panel", "vocab": vocab, "spec": spec.as_dict(),
        "samples": samples, "cut_rows": recs,
        "n_missing_cut": int(n_missing_cut),
        "n_outside_allowlist": int(len(outside)),
        "n_nonfinite_labels": int(len(bad)),
        "labels_sha256": C.sha256_file(C.SFEC_LABELS),
        "allowlist_sha256": C.sha256_file(C.PCQM_GIDS),
        "reference_S_ids": refs,
        "k_ref": int(freeze["k_ref"]),
        "k_ref_final": int(freeze.get("k_ref_final", freeze["k_ref"])),
        "n_samples": int(len(samples)), "n_graph_ok": int(ok_mask.sum()),
    }
    return out
