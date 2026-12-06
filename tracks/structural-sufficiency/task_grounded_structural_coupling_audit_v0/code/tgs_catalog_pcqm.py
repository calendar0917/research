"""Stage A: label-blind two-site catalogue for PCQM4Mv2.

Only the frozen SFEC v0 cell caches are read.  The 1M Train molecules are never
re-scanned: a second bridge is cut inside an existing exact context ``C``, the
pendant must be one of the frozen ``primary64`` S types, and the remaining
two-port core ``C0`` is the new grouping key.  No label is read here.

Frozen order: contexts are processed in increasing ``hash64(C_id)`` order, capped
at ``PCQM_TRAIN_CONTEXT_CAP`` / ``PCQM_VALID_CONTEXT_CAP``.  Every rectangle
decision (hash order, per-core cap, Fit/Check split) is made from structure and
identity alone.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from typing import Any

import numpy as np
import pandas as pd
from rdkit import Chem

import tgs_common as C
import tgs_fragment as F


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_stack(prefix: str) -> dict[str, Any]:
    base = C.SFEC0_DATA
    cells = np.load(base / f"cells_{prefix}.npz")
    ctab = pd.read_parquet(base / f"cells_{prefix}.C.parquet")
    stab = pd.read_parquet(base / f"cells_{prefix}.S.parquet")
    mtab = pd.read_parquet(base / f"cells_{prefix}.M.parquet")
    uni = np.load(base / f"cells_{prefix}.universe.npz") if (
        base / f"cells_{prefix}.universe.npz"
    ).exists() else None
    return {"cells": cells, "universe": uni, "C": ctab, "S": stab, "M": mtab}


def build(prefix: str, cap: int, tag: str) -> dict[str, Any]:
    t0 = time.time()
    st = load_stack(prefix)
    cells, uni, ctab, stab, mtab = st["cells"], st["universe"], st["C"], st["S"], st["M"]
    train_S = pd.read_parquet(C.SFEC0_DATA / "cells_pcqm_train_1m.S.parquet")
    train_uni = np.load(C.SFEC0_DATA / "cells_pcqm_train_1m.universe.npz")
    primary = train_uni["primary"]
    # primary64 is frozen on the Train S vocabulary; map by exact S_key string
    prim_keys = {str(train_S.S_key.iloc[i]) for i in np.flatnonzero(primary)}
    skey = {int(stab.S_id.iloc[i]): str(stab.S_key.iloc[i]) for i in range(len(stab))}
    pkeys = {str(stab.S_key.iloc[i]): int(stab.S_id.iloc[i]) for i in np.flatnonzero(
        np.asarray([str(k) in prim_keys for k in stab.S_key]))}
    log(f"{tag}: {len(pkeys)} primary S keys; cells={len(cells['row_id'])}")

    # "contains at least two different primary64 S types" is a property of the
    # real observed primary64 cells, not of the SFEC evaluation mask
    s_ids = np.asarray(sorted(pkeys.values()), dtype=np.int64)
    mask = np.isin(cells["S_id"], s_ids)
    ci = cells["C_id"][mask].astype(np.int64)
    si = cells["S_id"][mask].astype(np.int64)
    mi = cells["mol_id"][mask].astype(np.int64)
    order = np.lexsort((mi, si, ci))
    ci, si, mi = ci[order], si[order], mi[order]
    # unique (C, S, mol) rows; a cell is ambiguous when it maps to >1 molecule
    key = (ci * 100_003 + si) * 10_000_019 + mi
    uniq = np.ones(len(key), dtype=bool)
    uniq[1:] = key[1:] != key[:-1]
    ci, si, mi = ci[uniq], si[uniq], mi[uniq]
    key = (ci * 100_003 + si) * 10_000_019 + mi
    # a (C,S) pair with more than one molecule is excluded later (ambiguity)
    cs_key = ci * 100_003 + si
    multi = np.zeros(len(cs_key), dtype=np.int64)
    b = np.r_[0, np.flatnonzero(np.diff(cs_key)) + 1, cs_key.size]
    counts = np.diff(b)
    for g, cnt in enumerate(counts):
        if cnt > 1:
            multi[b[g]:b[g + 1]] = 1
    keep = multi == 0
    ci, si, mi = ci[keep], si[keep], mi[keep]
    log(f"{tag}: cells after unique-molecule rule {len(ci)} (dropped ambiguous {int((~keep).sum())})")

    ctx_key = ci
    b = np.r_[0, np.flatnonzero(np.diff(ctx_key)) + 1, ctx_key.size]
    sizes = np.diff(b)
    good = np.flatnonzero(sizes >= 2)
    ckey = ctab.C_key.to_numpy()
    chash = ctab.hash64.to_numpy().astype(np.uint64)
    cand_ctx = ci[b[good]]
    ord_ctx = np.argsort(chash[cand_ctx], kind="stable")
    cand_ctx = cand_ctx[ord_ctx]
    if len(cand_ctx) > cap:
        cand_ctx = cand_ctx[:cap]
    log(f"{tag}: {len(good)} contexts with >=2 primary cells; processing {len(cand_ctx)} (cap {cap})")

    # ---- second-cut catalogue -------------------------------------------------
    core_t: dict[str, dict[str, int]] = defaultdict(dict)      # core_key -> t_key -> C_id
    core_info: dict[str, dict[str, Any]] = {}
    n_cuts = 0
    n_primary_t = 0
    parse_fail = 0
    ctx_cells: dict[int, list[tuple[int, int]]] = {}
    for g in good:
        cid = int(ci[b[g]])
        ctx_cells[cid] = [(int(si[k]), int(mi[k])) for k in range(b[g], b[g + 1])]
    for j, cid in enumerate(cand_ctx.tolist()):
        mol = Chem.MolFromSmiles(str(ckey[cid]))
        if mol is None:
            parse_fail += 1
            continue
        cuts = F.cut_all_pendants(mol)
        n_cuts += len(cuts)
        for cut in cuts:
            tk = cut["t_key"]
            if tk not in pkeys:
                continue
            n_primary_t += 1
            ck = cut["core"]["core_key"]
            if tk in core_t[ck]:
                continue
            core_t[ck][tk] = int(cid)
            if ck not in core_info:
                core_info[ck] = {
                    "core_key": ck,
                    "core_group_key": cut["core"]["core_group_key"],
                    "n_core": int(cut["core"]["n_core"]),
                    "bond_type1": int(cut["core"]["bond_type1"]),
                    "bond_type2": int(cut["core"]["bond_type2"]),
                }
        if (j + 1) % 20000 == 0:
            log(f"{tag}: {j + 1}/{len(cand_ctx)} contexts, cores={len(core_t)}")

    log(f"{tag}: cuts={n_cuts} primaryT={n_primary_t} cores={len(core_t)} parse_fail={parse_fail}")

    # ---- rectangle enumeration + core-ordered greedy --------------------------
    ctx_s: dict[int, dict[int, int]] = {cid: dict(v) for cid, v in ctx_cells.items()}
    global_used: set[int] = set()
    accepted: list[dict[str, Any]] = []
    n_candidate = 0
    dropped_used = 0
    dropped_cap = 0
    cap_hit_cores = 0
    ENUM_CAP = 200_000
    core_order = sorted(
        [ck for ck, tm in core_t.items() if len(tm) >= 2],
        key=lambda ck: (C.key_hash(core_info[ck]["core_group_key"]),
                        core_info[ck]["core_group_key"]),
    )
    for ck in core_order:
        tmap = core_t[ck]
        info = core_info[ck]
        tkeys = sorted(tmap)
        local: list[dict[str, Any]] = []
        truncated = False
        for i in range(len(tkeys)):
            for j2 in range(i + 1, len(tkeys)):
                t0, t1 = tkeys[i], tkeys[j2]
                s0 = ctx_s[tmap[t0]]
                s1 = ctx_s[tmap[t1]]
                common = sorted(set(s0) & set(s1), key=lambda z: skey[z])
                if len(common) < 2:
                    continue
                for a in range(len(common)):
                    for bb in range(a + 1, len(common)):
                        sa, sb = common[a], common[bb]
                        m00, m10 = s0[sa], s0[sb]
                        m01, m11 = s1[sa], s1[sb]
                        if len({m00, m10, m01, m11}) != 4:
                            continue
                        s_lo, s_hi = (sa, sb) if skey[sa] < skey[sb] else (sb, sa)
                        local.append(
                            {
                                "core_key": ck,
                                "core_group_key": info["core_group_key"],
                                "n_core": info["n_core"],
                                "S0": s_lo,
                                "S1": s_hi,
                                "T0": t0,
                                "T1": t1,
                                "C0_id": tmap[t0],
                                "C1_id": tmap[t1],
                                "m00": m00,
                                "m10": m10,
                                "m01": m01,
                                "m11": m11,
                            }
                        )
                        if len(local) >= ENUM_CAP:
                            truncated = True
                            break
                    if truncated:
                        break
                if truncated:
                    break
            if truncated:
                break
        if truncated:
            cap_hit_cores += 1
        n_candidate += len(local)
        for rec in local:
            rec["rect_key"] = (
                f"{rec['core_key']}|{skey[rec['S0']]}-{skey[rec['S1']]}|{rec['T0']}|{rec['T1']}"
            )
            rec["hash"] = C.key_hash(rec["rect_key"])
            rec["core_hash"] = C.key_hash(rec["core_group_key"])
        local.sort(key=lambda r: (r["hash"], r["rect_key"]))
        taken = 0
        for rec in local:
            if taken >= C.MAX_RECT_PER_CORE:
                dropped_cap += 1
                continue
            mols = {rec["m00"], rec["m10"], rec["m01"], rec["m11"]}
            if mols & global_used:
                dropped_used += 1
                continue
            global_used |= mols
            taken += 1
            accepted.append(rec)
    log(
        f"{tag}: cores_ge2={len(core_order)} enumerated={n_candidate} accepted={len(accepted)} "
        f"dropped_cap={dropped_cap} dropped_molecule_dependency={dropped_used} "
        f"enum_cap_cores={cap_hit_cores}"
    )

    # ---- independent reassembly verification ---------------------------------
    mkey = mtab.set_index("mol_id")["mol_key"].to_dict()
    mol_by_id = {int(k): str(v) for k, v in mkey.items()}
    s_mol_cache: dict[str, Any] = {}
    verified, fail = [], defaultdict(int)
    for rec in accepted:
        cut_by_t: dict[str, Any] = {}
        for cid, t_key in ((rec["C1_id"], rec["T1"]), (rec["C0_id"], rec["T0"])):
            mol = Chem.MolFromSmiles(str(ckey[cid]))
            for cc in F.cut_all_pendants(mol):
                if cc["core"]["core_key"] == rec["core_key"] and cc["t_key"] == t_key:
                    cut_by_t[t_key] = cc
                    break
        if len(cut_by_t) != 2:
            fail["cut_not_found"] += 1
            continue
        ok = True
        for s_id, m_id, t_key in (
            (rec["S0"], rec["m00"], rec["T0"]),
            (rec["S1"], rec["m10"], rec["T0"]),
            (rec["S0"], rec["m01"], rec["T1"]),
            (rec["S1"], rec["m11"], rec["T1"]),
        ):
            cut = cut_by_t[t_key]
            if s_id not in s_mol_cache:
                s_mol_cache[s_id] = Chem.MolFromSmiles(str(stab.S_key.iloc[s_id]))
            got_stereo = F.assemble3(cut["core"], s_mol_cache[s_id], cut["t_mol"], stereo=True)
            got_graph = F.assemble3(cut["core"], s_mol_cache[s_id], cut["t_mol"], stereo=False)
            want = mol_by_id[m_id]
            if got_stereo != want:
                if got_graph != F.graph_smiles(want):
                    fail["graph_mismatch"] += 1
                    ok = False
                else:
                    fail["stereo_only_mismatch"] += 1
                    ok = False
                break
        if ok:
            verified.append(rec)
    log(f"{tag}: reassembly verified={len(verified)} failures={dict(fail)}")

    # ---- Fit/Check split on core_group, no molecule across roles -------------
    for rec in verified:
        rec["split"] = "Fit" if (rec["core_hash"] % 100) < 75 else "Check"
    mol_role: dict[str, set[str]] = defaultdict(set)
    for rec in verified:
        for k in ("m00", "m10", "m01", "m11"):
            mol_role[rec[k]].add(rec["split"])
    clash = {m for m, r in mol_role.items() if len(r) > 1}
    if clash:
        # move every rectangle touching a clashing molecule to Check
        for rec in verified:
            if any(rec[k] in clash for k in ("m00", "m10", "m01", "m11")):
                rec["split"] = "Check"
    log(f"{tag}: molecule-role clashes={len(clash)} (moved to Check)")

    return {
        "tag": tag,
        "prefix": prefix,
        "n_contexts_eligible": int(len(good)),
        "n_contexts_processed": int(len(cand_ctx)),
        "n_cuts": int(n_cuts),
        "n_primary_t": int(n_primary_t),
        "n_cores": int(len(core_t)),
        "n_candidate_rect": int(n_candidate),
        "n_accepted": int(len(accepted)),
        "n_verified": int(len(verified)),
        "dropped_cap": int(dropped_cap),
        "dropped_molecule_dependency": int(dropped_used),
        "reassembly_failures": dict(fail),
        "parse_fail": int(parse_fail),
        "rectangles": verified,
        "core_info": core_info,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="pcqm_train")
    ap.add_argument("--prefix", default="pcqm_train_1m")
    ap.add_argument("--cap", type=int, default=C.PCQM_TRAIN_CONTEXT_CAP)
    args = ap.parse_args()
    C.thread_limit()
    out = build(args.prefix, args.cap, args.tag)
    C.write_json(f"catalog_{args.tag}.json", {k: v for k, v in out.items() if k != "rectangles"})
    # the rectangle table is frozen in a compact, label-free CSV
    header = [
        "tag", "rect_id", "core_group_key", "core_key", "split", "n_core",
        "S0", "S1", "T0", "T1", "S0_key", "S1_key", "C0_id", "C1_id",
            "m00", "m10", "m01", "m11",
    ]
    rows = []
    stab = pd.read_parquet(C.SFEC0_DATA / f"cells_{args.prefix}.S.parquet")
    skey_all = {int(stab.S_id.iloc[i]): str(stab.S_key.iloc[i]) for i in range(len(stab))}
    for i, r in enumerate(out["rectangles"]):
        rows.append([
            args.tag, i, r["core_group_key"], r["core_key"], r["split"], r["n_core"],
            r["S0"], r["S1"], r["T0"], r["T1"], skey_all[r["S0"]], skey_all[r["S1"]],
            r["C0_id"], r["C1_id"],
            r["m00"], r["m10"], r["m01"], r["m11"],
        ])
    C.write_csv(f"catalog_{args.tag}.csv", header, rows)
    log(f"{args.tag}: wrote {len(rows)} rectangles")


if __name__ == "__main__":
    main()
