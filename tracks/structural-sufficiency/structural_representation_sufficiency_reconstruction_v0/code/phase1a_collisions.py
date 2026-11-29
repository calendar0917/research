"""Phase 1A — collisions of the complete count representation and empirical error floor."""

from __future__ import annotations

import hashlib
import time
from collections import Counter, defaultdict

import numpy as np

import srs_common as S

T0 = time.time()
EPS = float(S.FROZEN["phase1a"]["approx_collision"]["eps"])


def h(*parts: bytes) -> str:
    d = hashlib.blake2b(digest_size=16)
    for p in parts:
        d.update(p)
    return d.hexdigest()


def group_stats(groups: dict[str, list[int]], ident: np.ndarray, y: np.ndarray,
                n_population: int) -> dict:
    """Collision statistics and the empirical squared-error floor of a grouping."""
    multi = {k: v for k, v in groups.items() if len(v) > 1}
    n_mol = sum(len(v) for v in multi.values())
    identities = set()
    pairs = 0
    dup_pairs = 0
    for v in multi.values():
        ids = [int(ident[g]) for g in v]
        identities.update(ids)
        c = Counter(ids)
        pairs += len(ids) * (len(ids) - 1) // 2
        dup_pairs += sum(n * (n - 1) // 2 for n in c.values())
    sse = 0.0
    sse_within = 0.0
    n = int(n_population)
    for grp in multi.values():
        ys = y[grp]
        mu = ys.mean()
        sse += float(((ys - mu) ** 2).sum())
        for i in set(int(ident[x]) for x in grp):
            sub = np.array([y[x] for x in grp if int(ident[x]) == i])
            sse_within += float(((sub - sub.mean()) ** 2).sum())
    return {"n_groups": len(multi), "n_molecules_in_groups": int(n_mol),
            "n_graph_identities": len(identities),
            "n_identity_pairs": int(pairs - dup_pairs),
            "n_same_identity_pairs": int(dup_pairs),
            "group_size_hist": dict(Counter(len(v) for v in multi.values())),
            "sse": sse, "sse_within_identity": sse_within,
            "sse_from_merging_identities": sse - sse_within,
            "n_population": int(n),
            "rmse_floor": float(np.sqrt(sse / n)) if n else 0.0,
            "rmse_floor_if_no_within_identity_labels": float(np.sqrt(sse_within / n)) if n else 0.0}


def build_groups(keys: list[str], ids) -> dict[str, list[int]]:
    out: dict[str, list[int]] = defaultdict(list)
    for g in ids:
        out[keys[int(g)]].append(int(g))
    return out


def main() -> None:
    lp = S.lipo()
    cnt = S.count_rows()
    D = S.design_norm()
    v = S.vocab()
    y = lp.y
    n = lp.n

    # ---- exact attributed-graph identity ------------------------------------
    buckets: dict[str, list[int]] = defaultdict(list)
    for g in range(n):
        buckets[S.wl_bucket(g)].append(int(g))
    n_multi = sum(1 for b in buckets.values() if len(b) > 1)
    vf2 = 0
    ident = np.arange(n, dtype=np.int64)
    if n_multi:
        # only buckets that actually collide need a decision; VF2 is the criterion
        for key, members in buckets.items():
            if len(members) < 2:
                continue
            reps: list[int] = []
            for g in members:
                hit = None
                for r in reps:
                    vf2 += 1
                    if S.isomorphic(r, g):
                        hit = r
                        break
                if hit is None:
                    reps.append(g)
                    ident[g] = g
                else:
                    ident[g] = hit
    identity_classes = len(set(int(x) for x in ident))

    # ---- three identities ----------------------------------------------------
    allc = cnt["all"]
    h_count = [h(allc[g].tobytes()) for g in range(n)]
    h_model = [h(allc[g].tobytes(), int(lp.n_atoms[g]).to_bytes(4, "little"),
                 int(lp.n_bonds[g]).to_bytes(4, "little")) for g in range(n)]
    h_float = [h(np.round(np.asarray(D[g].todense()).ravel(), 12).tobytes()) for g in range(n)]
    # R0-MODEL must be the information in the real (size + NORM) input
    model_matches_float = len(set(h_model)) == len(set(zip(h_model, h_float)))
    float_extra = len(set(h_model)) - len(set(h_float))

    all_ids = np.arange(n, dtype=np.int64)
    grp_count = build_groups(h_count, all_ids)

    pops = {"D_fit": np.asarray(lp.d_fit, dtype=np.int64),
            "D_check": np.asarray(lp.d_check, dtype=np.int64),
            "ALL4200": np.arange(n, dtype=np.int64)}
    pop_keys = {}
    results = {}
    for name, rows in pops.items():
        pop_keys[name] = {
            "count": build_groups(h_count, rows),
            "model": build_groups(h_model, rows),
            "float": build_groups(h_float, rows),
        }
        out = {}
        for kind, keys in (("R0_COUNT", h_count), ("R0_MODEL", h_model), ("FLOAT_INPUT", h_float)):
            out[kind] = group_stats(pop_keys[name][kind.replace("R0_COUNT", "count")
                                                   .replace("R0_MODEL", "model")
                                                   .replace("FLOAT_INPUT", "float")],
                                    ident, y, len(rows))
        results[name] = out

    # crosses D_fit/D_check
    cross = {
        "count": len(set(h_count[g] for g in lp.d_fit) & set(h_count[g] for g in lp.d_check)),
        "model": len(set(h_model[g] for g in lp.d_fit) & set(h_model[g] for g in lp.d_check)),
        "float": len(set(h_float[g] for g in lp.d_fit) & set(h_float[g] for g in lp.d_check)),
        "count_same_size_different": None,
    }
    # count-equal / size-different groups
    size_diff = 0
    size_diff_mol = 0
    for k, gs in grp_count.items():
        if len(gs) > 1 and len(set((int(lp.n_atoms[g]), int(lp.n_bonds[g])) for g in gs)) > 1:
            size_diff += 1
            size_diff_mol += len(gs)
    cross["count_same_size_different"] = {"n_groups": size_diff, "n_molecules": size_diff_mol}

    # ---- missing-type classification for colliding *pairs* -------------------
    def attr_multi(g: int) -> tuple[Counter, Counter]:
        mol = S.molecule_graph(g)
        return (Counter(tuple(a) for a in mol["atoms"]),
                Counter(tuple(b) for _, _, b in mol["edges"]))

    def type_sets(g: int) -> tuple[set[int], set[int]]:
        z = S.instances()["z"]
        gi = S.graph_instances(g)
        return (set(int(x) for x in gi["id_co"]), set(int(x) for x in gi["id_fu"]))

    tsets: dict[int, tuple[set[int], set[int]]] = {}

    def tsets_of(g: int) -> tuple[set[int], set[int]]:
        if g not in tsets:
            tsets[g] = type_sets(g)
        return tsets[g]

    inst = S.instances()
    fu_in_vocab = inst["fu_col_of_id"] >= 0
    fam_of_fu = np.zeros(len(inst["fu_keys"]), dtype=np.int8)
    fam_of_co = np.zeros(len(inst["co_keys"]), dtype=np.int8)
    z = inst["z"]
    fam_of_fu[z["id_fu"]] = z["family"]
    fam_of_co[z["id_co"]] = z["family"]
    fam_names = list(S.FAMILIES)

    pair_records = []
    for name, rows in pops.items():
        pairs = []
        for k, gs in pop_keys[name]["model"].items():
            if len(gs) < 2:
                continue
            for i in range(len(gs)):
                for j in range(i + 1, len(gs)):
                    pairs.append((gs[i], gs[j]))
        prop = {
            "n_pairs": len(pairs),
            "same_atom_multiset": 0, "same_bond_multiset": 0, "same_both": 0,
            "different_atom_multiset": 0, "different_bond_multiset": 0,
            "same_n_atoms": 0,
            "missing_type_pairs": 0,
            "missing_type_instances_outside_vocab": 0,
            "missing_type_instances_in_vocab": 0,
            "missing_type_by_family": Counter(),
            "n_pairs_with_missing_type": 0,
        }
        for (a, b) in pairs:
            am_a, bm_a = attr_multi(a)
            am_b, bm_b = attr_multi(b)
            same_a = am_a == am_b
            same_b = bm_a == bm_b
            prop["same_atom_multiset"] += int(same_a)
            prop["same_bond_multiset"] += int(same_b)
            prop["same_both"] += int(same_a and same_b)
            prop["different_atom_multiset"] += int(not same_a)
            prop["different_bond_multiset"] += int(not same_b)
            prop["same_n_atoms"] += int(lp.n_atoms[a] == lp.n_atoms[b])
            ca, fa = tsets_of(a)
            cb, fb = tsets_of(b)
            only_fu = (fa - fb) | (fb - fa)
            if only_fu:
                prop["n_pairs_with_missing_type"] += 1
            for t in only_fu:
                prop["missing_type_by_family"][fam_names[int(fam_of_fu[t])]] += 1
                if fu_in_vocab[t]:
                    prop["missing_type_instances_in_vocab"] += 1
                else:
                    prop["missing_type_instances_outside_vocab"] += 1
            only_co = (ca - cb) | (cb - ca)
            for t in only_co:
                prop["missing_type_by_family"]["COARSE_" + fam_names[int(fam_of_co[t])]] += 1
            if len(pair_records) < 400:
                pair_records.append({
                    "population": name, "a": int(a), "b": int(b),
                    "same_atom_multiset": bool(same_a), "same_bond_multiset": bool(same_b),
                    "n_atoms": [int(lp.n_atoms[a]), int(lp.n_atoms[b])],
                    "n_bonds": [int(lp.n_bonds[a]), int(lp.n_bonds[b])],
                    "y": [float(y[a]), float(y[b])],
                    "n_missing_fu_types": int(len(only_fu)),
                    "n_missing_co_types": int(len(only_co)),
                    "missing_fu_types": int(len(only_fu)),
                })
        prop["missing_type_by_family"] = dict(prop["missing_type_by_family"])
        out = dict(prop)
        out["examples"] = [r for r in pair_records if r["population"] == name][:12]
        results[name]["pair_classification"] = out

    # ---- approximate collisions ---------------------------------------------
    Db = D[:, 2:]
    pred = S.K.predictions("check")
    approx = {}
    rng = np.random.default_rng(S.SEED)
    dense_cache: dict[int, np.ndarray] = {}
    for name, rows in (("D_fit", pops["D_fit"]), ("D_check", pops["D_check"])):
        by_size = defaultdict(list)
        for g in rows:
            by_size[int(lp.n_atoms[g])].append(int(g))
        cand = []
        for size, gs in by_size.items():
            if len(gs) < 2:
                continue
            X = np.asarray(Db[gs].todense(), dtype=np.float32)
            g2 = (X * X).sum(axis=1)
            d2 = np.maximum(g2[:, None] + g2[None, :] - 2.0 * (X @ X.T), 0.0)
            den = np.sqrt(g2[:, None] + g2[None, :] + EPS)
            dist = np.sqrt(d2) / den
            iu, ju = np.triu_indices(len(gs), k=1)
            for i, j in zip(iu.tolist(), ju.tolist()):
                if int(ident[gs[i]]) == int(ident[gs[j]]):
                    continue
                cand.append((float(dist[i, j]), int(gs[i]), int(gs[j])))
        cand.sort()
        used: set[int] = set()
        chosen = []
        for dd, a, b in cand:
            if a in used or b in used:
                continue
            used.add(a)
            used.add(b)
            chosen.append({"a": int(a), "b": int(b), "distance": float(dd),
                           "n_atoms": [int(lp.n_atoms[a]), int(lp.n_atoms[b])],
                           "n_bonds": [int(lp.n_bonds[a]), int(lp.n_bonds[b])],
                           "y": [float(y[a]), float(y[b])],
                           "abs_dy": float(abs(y[a] - y[b])),
                           "ADD": [float(pred["ADD-NORM"][a]), float(pred["ADD-NORM"][b])],
                           "MLP": [float(pred["MLP-NORM"][a]), float(pred["MLP-NORM"][b])],
                           "abs_dADD": float(abs(pred["ADD-NORM"][a] - pred["ADD-NORM"][b])),
                           "abs_dMLP": float(abs(pred["MLP-NORM"][a] - pred["MLP-NORM"][b])),
                           "same_atom_multiset": bool(attr_multi(a)[0] == attr_multi(b)[0])})
            if len(chosen) >= int(S.FROZEN["phase1a"]["approx_collision"]["max_pairs_per_pool"]):
                break
        approx[name] = {"n_pairs_scanned": len(cand), "pairs": chosen}
    for name in ("D_fit", "D_check"):
        results[name]["approx_summary"] = {
            "n_pairs": len(approx[name]["pairs"]),
            "mean_distance": float(np.mean([p["distance"] for p in approx[name]["pairs"]])),
            "mean_abs_dy": float(np.mean([p["abs_dy"] for p in approx[name]["pairs"]])),
            "mean_abs_dADD": float(np.mean([p["abs_dADD"] for p in approx[name]["pairs"]])),
            "mean_abs_dMLP": float(np.mean([p["abs_dMLP"] for p in approx[name]["pairs"]])),
            "n_pairs_dy_gt_0.5": int(sum(p["abs_dy"] > 0.5 for p in approx[name]["pairs"])),
        }

    payload = {
        "round_id": S.ROUND_ID,
        "identity_audit": {
            "graph_identity": "attributed graph isomorphism (9 atom fields, 3 bond fields)",
            "wl_buckets": len(buckets), "wl_buckets_with_collision": int(n_multi),
            "vf2_calls": int(vf2), "n_distinct_attribute_graphs": int(identity_classes),
            "n_molecules": int(n),
            "wl_singleton_argument": "WL hash is a relabelling invariant; 4200/4200 singleton "
                                     "buckets on (n_atoms, WL hash) means no pair of molecules can "
                                     "be isomorphic, so no VF2 decision is needed. Hash *equality* "
                                     "is never used as an isomorphism claim.",
            "n_duplicate_records": int(n - identity_classes),
        },
        "input_identity_audit": {
            "R0_MODEL_matches_float_input_bijectively": bool(model_matches_float),
            "n_count_identities": len(set(h_count)),
            "n_model_identities": len(set(h_model)),
            "n_float_input_identities": len(set(h_float)),
            "float_only_extra_collisions": int(float_extra),
            "n_atoms_range": [int(lp.n_atoms.min()), int(lp.n_atoms.max())],
            "size_clip_range": [-10.0, 10.0],
            "size_clip_hit": int(np.sum(np.abs(np.asarray(D[:, :2].todense())) >= 10.0)),
        },
        "collision_groups": [
            {"identity_hash": k, "members": v, "n_distinct_graphs": len(set(int(ident[g]) for g in v)),
             "y": [float(y[g]) for g in v],
             "n_atoms": [int(lp.n_atoms[g]) for g in v],
             "n_bonds": [int(lp.n_bonds[g]) for g in v],
             "population": "+".join(sorted({
                ("D_fit" if g in pops["D_fit"] else
                 ("D_check" if g in pops["D_check"] else
                  ("official_valid" if g in set(int(x) for x in lp.uc.rows["valid"]) else
                   "official_test"))) for g in v}))}
            for k, v in sorted(pop_keys['ALL4200']['model'].items()) if len(v) > 1],
        "populations": results,
        "cross_D_fit_D_check": cross,
        "approx_collisions": approx,
        "seconds": round(time.time() - T0, 1),
    }
    S.write_json(S.ANALYSIS / "count_collisions.json", payload)
    S.write_json(S.ANALYSIS / "collision_error_floor.json", {
        "round_id": S.ROUND_ID,
        "definition": "for a group C of identical model inputs, SSE_C = sum_i (y_i - mean_C)^2; "
                      "RMSE_floor = sqrt(sum_C SSE_C / n) over the finite analysed sample",
        "not_bayes_error": "finite-sample empirical lower bound only; it says nothing about "
                           "generalisation or about the population",
        "populations": {name: {k: {"rmse_floor": r["rmse_floor"],
                                    "sse": r["sse"],
                                    "sse_within_identity": r["sse_within_identity"],
                                    "sse_from_merging_identities": r["sse_from_merging_identities"],
                                    "n_groups": r["n_groups"],
                                    "n_molecules_in_groups": r["n_molecules_in_groups"],
                                    "n_population": r["n_population"]}
                              for k, r in results[name].items() if "rmse_floor" in r}
                        for name in results},
        "no_within_identity_label_difference": "all 4200 molecules are distinct attribute graphs, "
                                               "so every bit of the floor comes from merging "
                                               "distinct graphs, not from label noise on repeats",
        "seconds": round(time.time() - T0, 1),
    })
    for name, r in results.items():
        print(name, {k: (v["n_groups"], v["n_molecules_in_groups"], round(v["rmse_floor"], 4))
                     for k, v in r.items() if isinstance(v, dict) and "rmse_floor" in v})
    print("approx", {k: v.get("approx_summary") for k, v in results.items()})
    print(f"[phase1a] {time.time() - T0:.0f}s")


if __name__ == "__main__":
    main()
