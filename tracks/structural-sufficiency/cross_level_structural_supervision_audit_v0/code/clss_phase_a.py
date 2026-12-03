"""CLSS-v0 Phase A: label-free structural support, panels and frozen cases."""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from rdkit import Chem

import clss_common as C
import clss_data as D


FORBIDDEN_ACCESS = ("labels_train", "pcqm_labels", "pcqm_valid", "cells_pcqm_valid", "labels_valid")


def _hashes(obs: np.ndarray) -> np.ndarray:
    h = np.empty(len(obs), dtype=np.uint64)
    for k in range(len(obs)):
        h[k] = C.obs_hash_u64(obs[k])
    return h


def _signature_tables(lib: D.Library, anchor_ids: Iterable[int],
                      halogen_grouped: bool = False) -> tuple[dict[int, tuple],
                                                               dict[int, int],
                                                               dict[tuple, list[int]]]:
    sigs: dict[int, tuple] = {}
    for a in anchor_ids:
        mol = Chem.MolFromSmiles(lib.identities[int(a)])
        if mol is None:
            raise RuntimeError(f"anchor SMILES unparseable: {lib.identities[int(a)]}")
        sigs[int(a)] = C.composition_signature(mol, halogen_grouped=halogen_grouped)
    groups: dict[tuple, list[int]] = defaultdict(list)
    for a, s in sigs.items():
        groups[s].append(a)
    group_id: dict[int, int] = {}
    for g, (s, al) in enumerate(sorted(groups.items(), key=lambda kv: str(kv[0]))):
        for a in al:
            group_id[a] = g
    return sigs, group_id, dict(groups)


def _select_panels(obs: np.ndarray, parents: np.ndarray, hashes: np.ndarray,
                   matched: np.ndarray) -> dict[str, np.ndarray]:
    obs_par = np.column_stack([obs, parents]).astype(np.int32)
    order = C.lexsort_with_hash(obs_par, hashes)
    panel_disjoint = C.greedy_disjoint(
        obs_par, col_C=0, col_A=2, col_B=3, col_molA=6, col_molB=7, hashes=hashes
    )
    matched_all = np.flatnonzero(matched)
    if len(matched_all):
        sub = obs_par[matched_all]
        sub_h = hashes[matched_all]
        sel = C.greedy_disjoint(
            sub, col_C=0, col_A=2, col_B=3, col_molA=6, col_molB=7, hashes=sub_h
        )
        matched_disjoint = matched_all[sel]
    else:
        matched_disjoint = np.zeros(0, dtype=np.int64)
    # Structural case candidates: first 10 in PANEL-DISJOINT hash order,
    # supplemented by PANEL-ALL hash order if necessary.  Labels are not read.
    case = list(panel_disjoint[:10].tolist())
    if len(case) < 10:
        for k in order.tolist():
            if k not in case:
                case.append(int(k))
            if len(case) >= 10:
                break
    return {
        "panel_all_order": order.astype(np.int64),
        "panel_disjoint": panel_disjoint.astype(np.int64),
        "matched_all": matched_all.astype(np.int64),
        "matched_disjoint": matched_disjoint.astype(np.int64),
        "case_idx": np.asarray(case[:10], dtype=np.int64),
    }


def _pair_environment_counts(obs: np.ndarray, n_lib: int) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    A = obs[:, 2].astype(np.int64)
    B = obs[:, 3].astype(np.int64)
    pair = A * int(n_lib) + B
    uniq_pair, pair_counts = np.unique(pair, return_counts=True)
    # distinct exact environments per pair
    pe = np.unique(np.column_stack([pair, obs[:, 0].astype(np.int64)]), axis=0)
    pe_pair = pe[:, 0]
    env_per_pair = np.unique(pe_pair, return_counts=True)[1]
    return uniq_pair, pair_counts, {
        "n_anchor_pairs": int(len(uniq_pair)),
        "n_rooted_replacement_types": int(len(np.unique(obs[:, [2, 3, 4, 5]], axis=0))),
        "n_exact_environments": int(len(np.unique(obs[:, 0]))),
        "env_per_pair": C.quantiles(env_per_pair.tolist()),
        "pairs_with_ge2_envs": int(np.sum(env_per_pair >= 2)),
        "pairs_with_ge5_envs": int(np.sum(env_per_pair >= 5)),
        "pairs_with_ge10_envs": int(np.sum(env_per_pair >= 10)),
        "pairs_with_ge20_envs": int(np.sum(env_per_pair >= 20)),
        "pair_observation_counts": C.quantiles(pair_counts.tolist()),
    }


def _anchor_dependence(obs: np.ndarray, parents: np.ndarray, lib: D.Library) -> dict[str, Any]:
    A = obs[:, 2].astype(np.int64)
    B = obs[:, 3].astype(np.int64)
    freq = np.bincount(np.concatenate([A, B]), minlength=lib.n)
    used = np.flatnonzero(freq)
    top = sorted(used.tolist(), key=lambda x: int(freq[x]), reverse=True)[:10]
    order = np.argsort(-freq[used], kind="stable")
    cum = np.cumsum(freq[used][order])
    need50 = int(np.searchsorted(cum, 0.5 * cum[-1]) + 1) if len(cum) else 0
    # distinct rooted S per anchor
    sa = np.unique(np.column_stack([A, obs[:, 4].astype(np.int64)]), axis=0)
    sb = np.unique(np.column_stack([B, obs[:, 5].astype(np.int64)]), axis=0)
    s_all = np.unique(np.vstack([sa, sb]), axis=0)
    s_count = np.bincount(s_all[:, 0], minlength=lib.n)
    multi = np.flatnonzero(s_count >= 2)
    # duplicate identity dependence
    rc = lib.all_row_counts()
    dup_any = (rc[A] > 1) | (rc[B] > 1)
    pA = parents[:, 0].astype(np.int64)
    pB = parents[:, 1].astype(np.int64)
    dup_any |= (rc[pA] > 1) | (rc[pB] > 1)
    return {
        "n_anchors_used": int(len(used)),
        "top_anchors": [{"anchor_id": int(a), "canonical_smiles": lib.identities[int(a)],
                         "n_occurrences": int(freq[a])} for a in top],
        "max_anchor_share": float(freq.max() / max(1, freq.sum())),
        "anchors_covering_50pct": need50,
        "multi_port_anchors": int(len(multi)),
        "multi_port_anchor_fraction": float(len(multi) / max(1, len(used))),
        "rooted_s_per_anchor": C.quantiles(s_count[used].tolist()),
        "observations_with_any_duplicate_identity": int(dup_any.sum()),
        "fraction_observations_with_duplicate_identity": float(dup_any.mean()) if len(dup_any) else 0.0,
    }


def _same_cap_counts_pcqm(cells: dict[str, np.ndarray], S_info: dict[str, Any],
                          stereo_filter: bool = False) -> dict[str, Any]:
    Cv = cells["C_id"].astype(np.int64)
    Bv = cells["bond"].astype(np.int64)
    Sv = cells["S_id"].astype(np.int64)
    if stereo_filter:
        keep = cells["stereo_ok"].astype(bool)
        Cv, Bv, Sv = Cv[keep], Bv[keep], Sv[keep]
    ctx = Cv * 8 + Bv
    order = np.lexsort((Sv, ctx))
    Cs, Bs, Ss = Cv[order], Bv[order], Sv[order]
    cs = Cs * 8 + Bs
    starts = np.flatnonzero(np.r_[True, cs[1:] != cs[:-1]])
    ends = np.r_[starts[1:], len(cs)]
    n_pairs = 0
    n_groups = 0
    anchors = set()
    for s, e in zip(starts, ends):
        caps = S_info["cap_id"][Ss[s:e]]
        vals, counts = np.unique(caps, return_counts=True)
        for v, k in zip(vals, counts):
            if k >= 2:
                n_pairs += int(k * (k - 1) // 2)
                n_groups += 1
                anchors.add(int(v))
    return {
        "same_cap_diff_root_pairs": int(n_pairs),
        "same_cap_context_groups": int(n_groups),
        "same_cap_anchors": int(len(anchors)),
    }


def _same_cap_counts_mollipo(cells: list[dict[str, Any]]) -> dict[str, Any]:
    groups: dict[tuple, list[int]] = defaultdict(list)
    for cell in cells:
        if not cell["cap_S_ok"]:
            continue
        groups[(cell["C_key"], cell["bond_type"])].append(int(cell["cap_S_id"]))
    n_pairs = 0
    n_groups = 0
    anchors = set()
    for key, caps in groups.items():
        vals, counts = np.unique(np.asarray(caps), return_counts=True)
        for v, k in zip(vals, counts):
            if k >= 2:
                n_pairs += int(k * (k - 1) // 2)
                n_groups += 1
                anchors.add(int(v))
    return {
        "same_cap_diff_root_pairs": int(n_pairs),
        "same_cap_context_groups": int(n_groups),
        "same_cap_anchors": int(len(anchors)),
    }


def _renumbering_check_mollipo(cfg: dict[str, Any], lib: D.Library,
                               cells: list[dict[str, Any]], n_parents: int = 50) -> dict[str, Any]:
    rng = np.random.default_rng(0)
    by_parent: dict[int, set[tuple]] = defaultdict(set)
    for cell in cells:
        by_parent[int(cell["parent_idx"])].add((cell["S_key"], cell["C_key"], int(cell["bond_type"])))
    pids = sorted(by_parent)
    if len(pids) > n_parents:
        pids = rng.choice(pids, n_parents, replace=False).tolist()
    max_s = int(cfg["roles"]["max_s_heavy"])
    min_c = int(cfg["roles"]["min_env_heavy"])
    ok = 0
    bad = []
    for pid in pids:
        mol = lib.mols[int(pid)]
        perm = rng.permutation(mol.GetNumAtoms()).tolist()
        mol2 = Chem.RenumberAtoms(mol, perm)
        new = set()
        for bond in mol2.GetBonds():
            if bond.GetBondType() != Chem.BondType.SINGLE or bond.IsInRing():
                continue
            u, v = int(bond.GetBeginAtomIdx()), int(bond.GetEndAtomIdx())
            rw = Chem.RWMol(mol2)
            rw.RemoveBond(u, v)
            frags = Chem.GetMolFrags(rw)
            if len(frags) != 2:
                continue
            f0, f1 = set(frags[0]), set(frags[1])
            su, sv = (f0, f1) if u in f0 else (f1, f0)
            for side, other, dsrc, usrc in ((su, sv, v, u), (sv, su, u, v)):
                nS, nC = len(side), len(other)
                if nS < 1 or nS > max_s or nC < min_c:
                    continue
                try:
                    sk = C.fragment_key_from_mol(mol2, side, dsrc)
                    ck = C.fragment_key_from_mol(mol2, other, usrc)
                except Exception:
                    continue
                new.add((sk, ck, 1))
        if by_parent[pid] == new:
            ok += 1
        elif len(bad) < 3:
            bad.append({"parent": lib.identities[int(pid)],
                        "missing": list(by_parent[pid] - new)[:2],
                        "extra": list(new - by_parent[pid])[:2]})
    return {"parents_checked": len(pids), "parents_exact": ok,
            "parents_failed": len(pids) - ok, "examples": bad}


def _renumbering_check_pcqm(cfg: dict[str, Any], lib: D.Library,
                            S_info: dict[str, Any], C_keys: dict[int, str],
                            cells: dict[str, np.ndarray], n_parents: int = 50) -> dict[str, Any]:
    rng = np.random.default_rng(0)
    by_parent: dict[int, set[tuple]] = defaultdict(set)
    for k in range(len(cells["mol_id"])):
        by_parent[int(cells["mol_id"][k])].add((
            S_info["S_key"][int(cells["S_id"][k])],
            str(C_keys[int(cells["C_id"][k])]),
            int(cells["bond"][k]),
        ))
    pids = sorted(by_parent)
    if len(pids) > n_parents:
        pids = rng.choice(pids, n_parents, replace=False).tolist()
    max_s = int(cfg["datasets"]["pcqm"]["historical_limits"]["max_s_heavy"])
    min_c = int(cfg["datasets"]["pcqm"]["historical_limits"]["min_c_heavy"])
    ok = 0
    bad = []
    for mid in pids:
        mol = Chem.MolFromSmiles(lib.identities[int(mid)])
        perm = rng.permutation(mol.GetNumAtoms()).tolist()
        mol2 = Chem.RenumberAtoms(mol, perm)
        new = set()
        for bond in mol2.GetBonds():
            if bond.GetBondType() != Chem.BondType.SINGLE or bond.IsInRing():
                continue
            u, v = int(bond.GetBeginAtomIdx()), int(bond.GetEndAtomIdx())
            rw = Chem.RWMol(mol2)
            rw.RemoveBond(u, v)
            frags = Chem.GetMolFrags(rw)
            if len(frags) != 2:
                continue
            f0, f1 = set(frags[0]), set(frags[1])
            su, sv = (f0, f1) if u in f0 else (f1, f0)
            for side, other, dsrc, usrc in ((su, sv, v, u), (sv, su, u, v)):
                nS, nC = len(side), len(other)
                if nS < 1 or nS > max_s or nC < min_c or nC < 2 * nS:
                    continue
                sk = C.fragment_key_from_mol(mol2, side, dsrc)
                cap = C.cap_fragment_fast(sk)[0]
                if cap not in lib.id_index:
                    continue
                ck = C.fragment_key_from_mol(mol2, other, usrc)
                new.add((sk, ck, 1))
        if by_parent[mid] == new:
            ok += 1
        elif len(bad) < 3:
            bad.append({"parent": lib.identities[int(mid)],
                        "missing": list(by_parent[mid] - new)[:2],
                        "extra": list(new - by_parent[mid])[:2]})
    return {"parents_checked": len(pids), "parents_exact": ok,
            "parents_failed": len(pids) - ok, "examples": bad}


def _anchor_table(lib: D.Library, anchor_ids: np.ndarray,
                  sig_primary: dict[int, tuple], sig_group: dict[int, int],
                  sig_sens_group: dict[int, int]) -> list[dict[str, Any]]:
    out = []
    for a in sorted(anchor_ids.tolist()):
        mol = Chem.MolFromSmiles(lib.identities[int(a)])
        sig = sig_primary[int(a)]
        out.append({
            "anchor_id": int(a),
            "canonical_smiles": lib.identities[int(a)],
            "n_heavy": int(lib.n_heavy[int(a)]),
            "n_rows": int(len(lib.row_ids[int(a)])),
            "row_ids": [int(x) for x in lib.row_ids[int(a)]],
            "signature_primary": C.signature_dict(sig),
            "signature_primary_hash": C.sha256_text(str(sig))[:16],
            "signature_primary_group": int(sig_group[int(a)]),
            "signature_halogen_group": int(sig_sens_group[int(a)]),
        })
    return out


def _panel_records(lib: D.Library, obs: np.ndarray, parents: np.ndarray,
                   hashes: np.ndarray, idx: np.ndarray, matched: np.ndarray,
                   S_keys: list[str] | None, C_keys: dict[int, str] | list[str],
                   C_bonds: list[int] | None) -> list[dict[str, Any]]:
    out = []
    for k in idx.tolist():
        cid = int(obs[k, 0])
        b = int(obs[k, 1])
        A = int(obs[k, 2])
        B = int(obs[k, 3])
        SA = int(obs[k, 4])
        SB = int(obs[k, 5])
        ma = int(parents[k, 0])
        mb = int(parents[k, 1])
        if isinstance(C_keys, dict):
            ckey = str(C_keys[cid])
        else:
            ckey = str(C_keys[cid])
        s_a = S_keys[SA] if S_keys is not None else str(SA)
        s_b = S_keys[SB] if S_keys is not None else str(SB)
        out.append({
            "obs_index": int(k),
            "hash64": int(hashes[k]),
            "C_id": cid,
            "C_key": ckey,
            "bond_type": b,
            "A_id": A,
            "A_smiles": lib.identities[A],
            "B_id": B,
            "B_smiles": lib.identities[B],
            "S_A_id": SA,
            "S_A_key": s_a,
            "S_B_id": SB,
            "S_B_key": s_b,
            "parent_A_id": ma,
            "parent_A_smiles": lib.identities[ma],
            "parent_B_id": mb,
            "parent_B_smiles": lib.identities[mb],
            "matched_primary": bool(matched[k]),
        })
    return out


def run_mollipo(cfg: dict[str, Any], out_dir: Path) -> dict[str, Any]:
    t0 = time.perf_counter()
    cpu0 = time.process_time()
    lib, cells, meta = D.load_mollipo_bundle(cfg)
    obs, parents, obs_meta = D.mollipo_observations(cfg, lib, cells)
    hashes = _hashes(obs)
    anchor_ids = np.unique(obs[:, [2, 3]]) if len(obs) else np.zeros(0, dtype=int)
    sig_primary, sig_group, sig_groups = _signature_tables(lib, anchor_ids, False)
    sig_sens, sig_sens_group, sig_sens_groups = _signature_tables(lib, anchor_ids, True)
    if len(obs):
        matched = np.asarray([sig_group[int(a)] == sig_group[int(b)] for a, b in obs[:, [2, 3]]], dtype=bool)
        matched_sens = np.asarray([sig_sens_group[int(a)] == sig_sens_group[int(b)] for a, b in obs[:, [2, 3]]], dtype=bool)
    else:
        matched = np.zeros(0, dtype=bool)
        matched_sens = np.zeros(0, dtype=bool)
    panels = _select_panels(obs, parents, hashes, matched)
    same = _same_cap_counts_mollipo(cells)
    renum = _renumbering_check_mollipo(cfg, lib, cells)
    # support
    legal_cuts = len(cells)
    anchored_cuts = int(sum(1 for c in cells if c["cap_S_ok"]))
    both_cuts = int(sum(1 for c in cells if c["cap_S_ok"] and c["cap_C_ok"]))
    parent_anchor = len({int(c["parent_idx"]) for c in cells if c["cap_S_ok"]})
    parent_legal = len({int(c["parent_idx"]) for c in cells})
    if len(obs):
        _, _, pair_stats = _pair_environment_counts(obs, lib.n)
        dep = _anchor_dependence(obs, parents, lib)
    else:
        pair_stats = {"n_anchor_pairs": 0, "n_rooted_replacement_types": 0,
                      "n_exact_environments": 0}
        dep = {}
    main_pairs = int(pair_stats["n_anchor_pairs"])
    main_disjoint = int(len(panels["panel_disjoint"]))
    matched_disjoint = int(len(panels["matched_disjoint"]))
    main_support_ok = main_pairs >= int(cfg["support_lines"]["main_min_anchor_pairs"]) and \
        main_disjoint >= int(cfg["support_lines"]["main_min_panel_disjoint"])
    matched_support_ok = matched_disjoint >= int(cfg["support_lines"]["matched_min_panel_disjoint"])
    support = {
        "anchor_library_size": int(lib.is_anchor.sum()),
        "parent_library_size": int(lib.is_parent.sum()),
        "legal_cuts_oriented": int(legal_cuts),
        "anchored_cuts": int(anchored_cuts),
        "anchored_fraction": float(anchored_cuts / legal_cuts) if legal_cuts else None,
        "parents_with_anchor": int(parent_anchor),
        "parents_legal": int(parent_legal),
        "parents_with_anchor_fraction": float(parent_anchor / parent_legal) if parent_legal else None,
        "both_sides_cap_in_library": int(both_cuts),
        "both_sides_fraction_of_legal": float(both_cuts / legal_cuts) if legal_cuts else None,
        "observations_raw": int(obs_meta["raw_pair_observations"]),
        "observations_dedup": int(obs_meta["dedup_observations"]),
        "observations_stereo_ok": int(len(obs)),
        "same_cap_diff_root_pairs": int(same["same_cap_diff_root_pairs"]),
        "same_cap_context_groups": int(same["same_cap_context_groups"]),
        "same_cap_anchors": int(same["same_cap_anchors"]),
        "n_anchor_pairs": int(main_pairs),
        "n_rooted_replacement_types": int(pair_stats["n_rooted_replacement_types"]),
        "n_exact_environments": int(pair_stats["n_exact_environments"]),
        "n_parents_in_observations": int(len(np.unique(parents))) if len(parents) else 0,
        "panel_all_size": int(len(obs)),
        "panel_disjoint_size": int(main_disjoint),
        "matched_all_size": int(matched.sum()),
        "matched_disjoint_size": int(matched_disjoint),
        "matched_sensitivity_all_size": int(matched_sens.sum()),
        "main_support_ok": bool(main_support_ok),
        "matched_support_ok": bool(matched_support_ok),
        "support_status": ("SUFFICIENT" if main_support_ok and matched_support_ok else
                           ("INSUFFICIENT_MATCHED_SUPPORT" if main_support_ok else
                            "INSUFFICIENT_CROSS_LEVEL_SUPPORT")),
        "pair_environment_stats": pair_stats,
        "anchor_dependence": dep,
        "stereo": {k: v for k, v in meta.items() if k.startswith("stereo_")},
        "renumbering": renum,
    }
    panel = {
        "dataset": "mollipo",
        "tag": "mollipo",
        "config_sha256": C.config_sha256(cfg),
        "data_meta": {k: v for k, v in meta.items() if k not in ("npz_sha256",)},
        "npz_sha256": meta.get("npz_sha256"),
        "anchor_table": _anchor_table(lib, anchor_ids, sig_primary, sig_group, sig_sens_group),
        "S_keys": obs_meta["S_keys"],
        "C_keys": obs_meta["C_keys"],
        "C_bonds": obs_meta["C_bonds"],
        "panel_all": [int(x) for x in panels["panel_all_order"].tolist()],
        "panel_disjoint": _panel_records(lib, obs, parents, hashes,
                                          panels["panel_disjoint"], matched,
                                          obs_meta["S_keys"], obs_meta["C_keys"],
                                          obs_meta["C_bonds"]),
        "matched_all": [int(x) for x in panels["matched_all"].tolist()],
        "matched_disjoint": _panel_records(lib, obs, parents, hashes,
                                            panels["matched_disjoint"], matched,
                                            obs_meta["S_keys"], obs_meta["C_keys"],
                                            obs_meta["C_bonds"]),
        "case_idx_structural": [int(x) for x in panels["case_idx"].tolist()],
        "counts": support,
        "signature_groups_primary": len(sig_groups),
        "signature_groups_halogen": len(sig_sens_groups),
        "signature_groups_primary_ge2": int(sum(len(v) >= 2 for v in sig_groups.values())),
        "signature_groups_halogen_ge2": int(sum(len(v) >= 2 for v in sig_sens_groups.values())),
        "observations_file": "observations_mollipo.npz",
    }
    identity = {
        "dataset": "mollipo",
        "phase_a_label_free": True,
        "access_log": D.ACCESS_LOG,
        "forbidden_access_found": [x for x in D.ACCESS_LOG
                                   if any(f in str(x.get("path", "")) for f in FORBIDDEN_ACCESS)],
        "role_disjoint": int(len(set(lib.anchor_ids().tolist()) & set(lib.parent_ids().tolist()))),
        "row_identity_mismatch": int(meta.get("graph_smiles_atom_mismatch_rows", 0)
                                     + meta.get("graph_smiles_bond_mismatch_rows", 0)),
        "parse_fail_rows": int(meta.get("parse_fail_rows", 0)),
        "multi_component_rows": int(meta.get("multi_component_rows", 0)),
        "duplicate_identities": int(sum(1 for x in lib.row_ids if len(x) > 1)),
        "renumbering": renum,
        "stereo": {k: v for k, v in meta.items() if k.startswith("stereo_")},
        "parent_reconstruction": {k: v for k, v in meta.items() if k.startswith("stereo_")},
        "panel_disjoint_constraints": _check_disjoint_constraints(obs, parents, panels["panel_disjoint"]),
        "same_cap": same,
        "checks_passed": bool(
            not [x for x in D.ACCESS_LOG if any(f in str(x.get("path", "")) for f in FORBIDDEN_ACCESS)]
            and len(set(lib.anchor_ids().tolist()) & set(lib.parent_ids().tolist())) == 0
            and meta.get("graph_smiles_atom_mismatch_rows", 0) == 0
            and meta.get("graph_smiles_bond_mismatch_rows", 0) == 0
            and renum["parents_failed"] == 0
        ),
    }
    # save numeric observations for Phase B
    np.savez_compressed(
        out_dir / "observations_mollipo.npz",
        obs=obs.astype(np.int32),
        parents=parents.astype(np.int32),
        hashes=hashes.astype(np.uint64),
        panel_all_order=panels["panel_all_order"].astype(np.int64),
        panel_disjoint=panels["panel_disjoint"].astype(np.int64),
        matched_all=panels["matched_all"].astype(np.int64),
        matched_disjoint=panels["matched_disjoint"].astype(np.int64),
        case_idx=panels["case_idx"].astype(np.int64),
        matched=matched.astype(np.uint8),
        matched_sensitivity=matched_sens.astype(np.uint8),
    )
    panel["observations_sha256"] = C.sha256_file(out_dir / "observations_mollipo.npz")
    support["elapsed_seconds"] = round(time.perf_counter() - t0, 1)
    support["cpu_seconds"] = round(time.process_time() - cpu0, 1)
    support["peak_rss_mb"] = C.peak_rss_mb()
    if support.get("legal_cuts_oriented") is None:
        support["legal_cuts_oriented"] = support.get("legal_cuts_raw", support.get("legal_cuts"))
    if support.get("anchored_cuts") is None:
        support["anchored_cuts"] = support.get("anchored_cuts_raw", support.get("anchored"))
    if support.get("n_contexts") is None:
        support["n_contexts"] = support.get("n_exact_environments")
    if support.get("n_environments") is None:
        support["n_environments"] = support.get("n_exact_environments")
    return {"support": support, "identity": identity, "panel": panel}


def _check_disjoint_constraints(obs: np.ndarray, parents: np.ndarray, idx: np.ndarray) -> dict[str, Any]:
    if len(idx) == 0:
        return {"ok": True, "n": 0}
    A = obs[idx, 2]
    B = obs[idx, 3]
    ma = parents[idx, 0]
    mb = parents[idx, 1]
    Cc = obs[idx, 0]
    anchors = np.concatenate([A, B])
    ps = np.concatenate([ma, mb])
    ok_anchor = len(np.unique(anchors)) == len(anchors)
    ok_parent = len(np.unique(ps)) == len(ps)
    ok_context = len(np.unique(Cc)) == len(Cc)
    pair = A.astype(np.int64) * 10_000_000 + B
    ok_pair = len(np.unique(pair)) == len(pair)
    return {"ok": bool(ok_anchor and ok_parent and ok_context and ok_pair),
            "n": int(len(idx)), "anchor_disjoint": bool(ok_anchor),
            "parent_disjoint": bool(ok_parent), "context_disjoint": bool(ok_context),
            "pair_unique": bool(ok_pair)}


def run_pcqm(cfg: dict[str, Any], tag: str, out_dir: Path) -> dict[str, Any]:
    t0 = time.perf_counter()
    cpu0 = time.process_time()
    b = D.load_pcqm_bundle(cfg, tag)
    lib = b.lib
    obs = b.obs
    parents = b.obs_parents
    hashes = _hashes(obs)
    anchor_ids = np.unique(obs[:, [2, 3]]) if len(obs) else np.zeros(0, dtype=int)
    sig_primary, sig_group, sig_groups = _signature_tables(lib, anchor_ids, False)
    sig_sens, sig_sens_group, sig_sens_groups = _signature_tables(lib, anchor_ids, True)
    if len(obs):
        matched = np.asarray([sig_group[int(a)] == sig_group[int(b_)] for a, b_ in obs[:, [2, 3]]], dtype=bool)
        matched_sens = np.asarray([sig_sens_group[int(a)] == sig_sens_group[int(b_)] for a, b_ in obs[:, [2, 3]]], dtype=bool)
    else:
        matched = np.zeros(0, dtype=bool)
        matched_sens = np.zeros(0, dtype=bool)
    panels = _select_panels(obs, parents, hashes, matched)
    same_all = _same_cap_counts_pcqm(b.cells, b.S_info, stereo_filter=False)
    same_ok = _same_cap_counts_pcqm(b.cells, b.S_info, stereo_filter=True)
    renum = _renumbering_check_pcqm(cfg, lib, b.S_info, b.C_info["C_key"], b.cells)
    cm = b.cell_meta
    cells = b.cells
    both_sides = int(np.sum(b.C_info["cap_ok"][cells["C_id"]]))
    both_anchor = int(np.sum(
        b.C_info["cap_ok"][cells["C_id"]] &
        lib.is_anchor[b.C_info["cap_id"][cells["C_id"]]]
    ))
    if len(obs):
        _, _, pair_stats = _pair_environment_counts(obs, lib.n)
        dep = _anchor_dependence(obs, parents, lib)
        parent_ids = np.unique(parents.reshape(-1))
        scaffolds = set()
        for mid in parent_ids.tolist():
            mol = Chem.MolFromSmiles(lib.identities[int(mid)])
            if mol is None:
                continue
            scaffolds.add(C.scaffold_smiles(mol))
        n_parents_obs = int(len(parent_ids))
        n_scaffolds_obs = int(len(scaffolds))
    else:
        pair_stats = {"n_anchor_pairs": 0, "n_rooted_replacement_types": 0,
                      "n_exact_environments": 0}
        dep = {}
        n_parents_obs = 0
        n_scaffolds_obs = 0
    main_pairs = int(pair_stats["n_anchor_pairs"])
    main_disjoint = int(len(panels["panel_disjoint"]))
    matched_disjoint = int(len(panels["matched_disjoint"]))
    main_support_ok = main_pairs >= int(cfg["support_lines"]["main_min_anchor_pairs"]) and \
        main_disjoint >= int(cfg["support_lines"]["main_min_panel_disjoint"])
    matched_support_ok = matched_disjoint >= int(cfg["support_lines"]["matched_min_panel_disjoint"])
    # reasm flag agreement on cells that needed reconstruction
    need = cells["need_recon"].astype(bool)
    flag = cells["reasm_stereo"]
    checked = need & (flag != -1)
    agree = int(np.sum((cells["stereo_ok_recon"].astype(int) == flag.astype(int)) & checked))
    support = {
        "anchor_library_size": int(lib.is_anchor.sum()),
        "parent_library_size": int(lib.is_parent.sum()),
        "legal_cuts_raw": int(cm["n_cells_parent_ge13"]),
        "unique_legal_cells": int(cm["n_unique_legal_cells"]),
        "anchored_cuts_raw": int(cm["n_cells_anchored"]),
        "unique_anchored_cells": int(cm["n_unique_anchored_cells"]),
        "anchored_fraction": float(cm["n_unique_anchored_cells"] / cm["n_unique_legal_cells"])
        if cm["n_unique_legal_cells"] else None,
        "parents_with_anchor": int(cm["n_unique_anchored_parents"]),
        "parents_legal": int(cm["n_unique_legal_parents"]),
        "parents_with_anchor_fraction": float(cm["n_unique_anchored_parents"] / cm["n_unique_legal_parents"])
        if cm["n_unique_legal_parents"] else None,
        "both_sides_cap_in_library": int(both_sides),
        "both_sides_fraction_of_legal": float(both_sides / cm["n_unique_legal_cells"])
        if cm["n_unique_legal_cells"] else None,
        "both_sides_anchor_fraction_of_legal": float(both_anchor / cm["n_unique_legal_cells"])
        if cm["n_unique_legal_cells"] else None,
        "observations_raw": int(cm["obs_all_before_stereo_filter"]["raw_pair_observations"]),
        "observations_dedup": int(cm["obs_all_before_stereo_filter"]["dedup_observations"]),
        "observations_stereo_ok": int(cm["obs"]["dedup_observations"]),
        "same_cap_diff_root_pairs_all": int(same_all["same_cap_diff_root_pairs"]),
        "same_cap_diff_root_pairs_stereo_ok": int(same_ok["same_cap_diff_root_pairs"]),
        "same_cap_context_groups_all": int(same_all["same_cap_context_groups"]),
        "same_cap_anchors_all": int(same_all["same_cap_anchors"]),
        "n_anchor_pairs": int(main_pairs),
        "n_rooted_replacement_types": int(pair_stats["n_rooted_replacement_types"]),
        "n_exact_environments": int(pair_stats["n_exact_environments"]),
        "n_parents_in_observations": n_parents_obs,
        "n_parent_scaffolds_in_observations": n_scaffolds_obs,
        "panel_all_size": int(len(obs)),
        "panel_disjoint_size": int(main_disjoint),
        "matched_all_size": int(matched.sum()),
        "matched_disjoint_size": int(matched_disjoint),
        "matched_sensitivity_all_size": int(matched_sens.sum()),
        "main_support_ok": bool(main_support_ok),
        "matched_support_ok": bool(matched_support_ok),
        "support_status": ("SUFFICIENT" if main_support_ok and matched_support_ok else
                           ("INSUFFICIENT_MATCHED_SUPPORT" if main_support_ok else
                            "INSUFFICIENT_CROSS_LEVEL_SUPPORT")),
        "pair_environment_stats": pair_stats,
        "anchor_dependence": dep,
        "reconstruction": {k: v for k, v in cm.items() if k not in ("obs",)},
        "C_side_scope": b.C_info["summary"],
        "reasm_flag_agreement": {
            "cells_checked": int(checked.sum()),
            "agree": agree,
            "agreement": float(agree / int(checked.sum())) if int(checked.sum()) else None,
            "final_stereo_ok_cells": int(cells["stereo_ok"].sum()),
            "stereo_ok_recon_cells": int(cells["stereo_ok_recon"].sum()),
        },
        "renumbering": renum,
        "elapsed_seconds": round(time.perf_counter() - t0, 1),
        "cpu_seconds": round(time.process_time() - cpu0, 1),
        "peak_rss_mb": C.peak_rss_mb(),
    }
    if support.get("legal_cuts_oriented") is None:
        support["legal_cuts_oriented"] = support.get("legal_cuts_raw", support.get("legal_cuts"))
    if support.get("anchored_cuts") is None:
        support["anchored_cuts"] = support.get("anchored_cuts_raw", support.get("anchored"))
    if support.get("n_contexts") is None:
        support["n_contexts"] = support.get("n_exact_environments")
    if support.get("n_environments") is None:
        support["n_environments"] = support.get("n_exact_environments")
    panel = {
        "dataset": "pcqm4m-v2",
        "tag": tag,
        "config_sha256": C.config_sha256(cfg),
        "data_meta": b.meta,
        "anchor_table": _anchor_table(lib, anchor_ids, sig_primary, sig_group, sig_sens_group),
        "panel_disjoint": _panel_records(lib, obs, parents, hashes,
                                          panels["panel_disjoint"], matched,
                                          b.S_info["S_key"], b.C_info["C_key"], None),
        "matched_all": [int(x) for x in panels["matched_all"].tolist()],
        "matched_disjoint": _panel_records(lib, obs, parents, hashes,
                                            panels["matched_disjoint"], matched,
                                            b.S_info["S_key"], b.C_info["C_key"], None),
        "case_idx_structural": [int(x) for x in panels["case_idx"].tolist()],
        "counts": support,
        "signature_groups_primary": len(sig_groups),
        "signature_groups_halogen": len(sig_sens_groups),
        "signature_groups_primary_ge2": int(sum(len(v) >= 2 for v in sig_groups.values())),
        "signature_groups_halogen_ge2": int(sum(len(v) >= 2 for v in sig_sens_groups.values())),
        "observations_file": f"observations_{tag}.npz",
    }
    identity = {
        "dataset": "pcqm4m-v2",
        "tag": tag,
        "phase_a_label_free": True,
        "access_log": D.ACCESS_LOG,
        "forbidden_access_found": [x for x in D.ACCESS_LOG
                                   if any(f in str(x.get("path", "")) for f in FORBIDDEN_ACCESS)],
        "role_disjoint": int(len(set(lib.anchor_ids().tolist()) & set(lib.parent_ids().tolist()))),
        "row_identity_mismatch": int(b.meta.get("row_identity_mismatch", -1)),
        "parse_fail_rows": int(b.meta.get("parse_fail_rows", -1)),
        "unmapped_rows": int(b.meta.get("unmapped_rows", -1)),
        "gids_in_official_train": int(b.meta.get("gids_in_official_train", -1)),
        "duplicate_identities": int(sum(1 for x in lib.row_ids if len(x) > 1)),
        "renumbering": renum,
        "parent_reconstruction": {k: v for k, v in cm.items() if k != "obs"},
        "panel_disjoint_constraints": _check_disjoint_constraints(obs, parents, panels["panel_disjoint"]),
        "same_cap": {"all": same_all, "stereo_ok": same_ok},
        "checks_passed": bool(
            not [x for x in D.ACCESS_LOG if any(f in str(x.get("path", "")) for f in FORBIDDEN_ACCESS)]
            and b.meta.get("gids_in_official_train") == b.meta.get("n_rows")
            and b.meta.get("row_identity_mismatch") == 0
            and len(set(lib.anchor_ids().tolist()) & set(lib.parent_ids().tolist())) == 0
            and cm.get("n_cells_graph_fail", 1) == 0
            and renum["parents_failed"] == 0
        ),
    }
    parent_ids = np.unique(parents.reshape(-1)) if len(parents) else np.zeros(0, dtype=int)
    parent_lens = np.asarray([len(lib.row_ids[int(m)]) for m in parent_ids], dtype=np.int64)
    parent_ptr = np.r_[0, np.cumsum(parent_lens)].astype(np.int64)
    parent_rows = np.concatenate([np.asarray(lib.row_ids[int(m)], dtype=np.int64)
                                  for m in parent_ids]) if len(parent_ids) else np.zeros(0, dtype=np.int64)
    anchor_lens = np.asarray([len(lib.row_ids[int(a)]) for a in anchor_ids], dtype=np.int64)
    anchor_ptr = np.r_[0, np.cumsum(anchor_lens)].astype(np.int64)
    anchor_rows = np.concatenate([np.asarray(lib.row_ids[int(a)], dtype=np.int64)
                                  for a in anchor_ids]) if len(anchor_ids) else np.zeros(0, dtype=np.int64)
    cell_lut = np.full(int(b.cells["cell_idx"].max()) + 1, -1, dtype=np.int32)
    cell_lut[b.cells["cell_idx"].astype(np.int64)] = b.cells["cut_id"].astype(np.int32)
    obs_cut_ids = cell_lut[b.obs_cell_idx.astype(np.int64)].astype(np.int32)
    np.savez_compressed(
        out_dir / f"observations_{tag}.npz",
        obs=obs.astype(np.int32),
        parents=parents.astype(np.int32),
        obs_cells=b.obs_cell_idx.astype(np.int32),
        obs_cut_ids=obs_cut_ids,
        hashes=hashes.astype(np.uint64),
        panel_all_order=panels["panel_all_order"].astype(np.int64),
        panel_disjoint=panels["panel_disjoint"].astype(np.int64),
        matched_all=panels["matched_all"].astype(np.int64),
        matched_disjoint=panels["matched_disjoint"].astype(np.int64),
        case_idx=panels["case_idx"].astype(np.int64),
        matched=matched.astype(np.uint8),
        matched_sensitivity=matched_sens.astype(np.uint8),
        anchor_ids=anchor_ids.astype(np.int32),
        anchor_row_ptr=anchor_ptr,
        anchor_row_gids=anchor_rows,
        parent_ids=parent_ids.astype(np.int32),
        parent_row_ptr=parent_ptr,
        parent_row_gids=parent_rows,
    )
    panel["observations_sha256"] = C.sha256_file(out_dir / f"observations_{tag}.npz")
    return {"support": support, "identity": identity, "panel": panel}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["mollipo", "pcqm"], required=True)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    cfg = C.load_config()
    out_dir = C.resolve(args.out) if args.out else C.track_dir() / "analysis"
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.dataset == "mollipo":
        tag = "mollipo"
        result = run_mollipo(cfg, out_dir)
    else:
        tag = args.tag or "pcqm_1m"
        result = run_pcqm(cfg, tag, out_dir)
    C.json_dump(out_dir / f"phase_a_{tag}.json", result)
    print(json.dumps({"tag": tag, "support": result["support"].get("support_status"),
                      "panel_disjoint": result["support"].get("panel_disjoint_size"),
                      "anchor_pairs": result["support"].get("n_anchor_pairs"),
                      "matched_disjoint": result["support"].get("matched_disjoint_size"),
                      "checks": result["identity"].get("checks_passed")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
