"""Phase 3E/3F — knowledge candidates and deterministic real-pair cases."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import skr_common as K
from phase1_pairs import pair_key
from phase2_global import models_for

KNOWN_MAIN = {2811: "historical_column_2811", 2230: "historical_column_2230"}


def smiles(dataset: str) -> np.ndarray:
    if dataset == "hiv":
        return np.load(K.U.HIV_RAW)["smiles"].astype(str)
    return np.asarray(K.U.Lipo().smiles)


def presence(ds, rows: np.ndarray) -> np.ndarray:
    X = ds.structure_counts()[rows]
    return np.asarray((X > 0).todense(), dtype=np.float32)


def recurrence_fit(dataset: str, ds) -> np.ndarray:
    z = np.load(K.DATA / f"pairs_{dataset}_fit.npz", allow_pickle=True)
    ga, gb = z["a_g"].astype(np.int64), z["b_g"].astype(np.int64)
    X = ds.structure_counts().tocsr()
    rec = np.zeros(ds.n_struct, dtype=np.int64)
    for a, b in zip(ga, gb):
        nA = np.asarray(X.getrow(a).toarray()).ravel()
        nB = np.asarray(X.getrow(b).toarray()).ravel()
        rec += (nA != nB)
    return rec


def cooccurrence(ds, rows: np.ndarray, j: int, top: int = 5) -> list[dict]:
    P = presence(ds, rows)
    x = P[:, j]
    if x.std() == 0:
        return []
    corr = ((P - P.mean(axis=0)) * (x - x.mean())[:, None]).mean(axis=0)
    corr /= np.maximum(P.std(axis=0) * x.std(), 1e-12)
    order = np.argsort(-np.abs(corr))
    out = []
    for c in order:
        if c == j:
            continue
        out.append({"column": int(c), "canonical_key": str(ds.keys[c]),
                    "granularity": str(ds.granularity[c]), "family": str(ds.family[c]),
                    "presence_corr": float(corr[c]),
                    "support_doc": int((P[:, c] > 0).sum())})
        if len(out) >= top:
            break
    return out


def profile(dataset: str, scope: str, col: int, eval_rows: np.ndarray,
            arm_scope: str, arm: str = "ADD-NORM") -> dict[str, Any]:
    ds = K.data(dataset, scope)
    X = ds.structure_counts().tocsr()
    rows = np.asarray(eval_rows, dtype=np.int64)
    cnt = np.asarray(X[rows, col].todense()).ravel().astype(np.int64)
    y = ds.y[rows]
    params = K.additive_params(K.RUNS / dataset / arm_scope / arm / f"{arm}.pt")
    meta = params["meta"]
    # contribution at actual input
    den = (np.sqrt(np.maximum(ds.n_atoms[rows].astype(float), 1.0))
           if arm.endswith("NORM") else np.full(rows.size, np.sqrt(float(meta["n_ref"]))))
    x = cnt / den
    a = float(params["a"][col]); v = params["v"][col]; t = params["t"][col]
    r = np.maximum(x[:, None] - t, 0.0) - np.maximum(-t, 0.0)
    f = a * x + (v * r).sum(axis=1)
    groups = {}
    for name, sel in (("0", cnt == 0), ("1", cnt == 1), ("2+", cnt >= 2)):
        if sel.sum() == 0:
            groups[name] = {"n": 0}
            continue
        groups[name] = {"n": int(sel.sum()), "mean_y": float(y[sel].mean()),
                        "mean_contribution": float(f[sel].mean()),
                        "count_median": int(np.median(cnt[sel]))}
    return {"scope": scope, "column": int(col), "canonical_key": str(ds.keys[col]),
            "granularity": str(ds.granularity[col]), "family": str(ds.family[col]),
            "support_eval_rows": int((cnt > 0).sum()),
            "groups": groups,
            "corr_count_y": float(np.corrcoef(cnt, y)[0, 1]) if cnt.std() > 0 else None,
            "cooccurrence": cooccurrence(ds, K.internal()[f"{dataset}_fit"], col, 5),
            "parent_column": int(ds.parent[col]) if ds.parent[col] >= 0 else None,
            "parent_key": (str(ds.keys[int(ds.parent[col])]) if ds.parent[col] >= 0 else None)}


def select_candidates(dataset: str) -> list[dict]:
    ds = K.data(dataset, "check")
    internal = K.internal()
    fit = internal[f"{dataset}_fit"]
    doc, scaf = ds.support(fit)
    rec = recurrence_fit(dataset, ds)
    st = pd.read_csv(K.ANALYSIS / f"function_stability_{dataset}.csv")
    st = st.set_index("structure_column")
    # actual D_fit contribution RMS under the D_fit-only ADD-NORM model
    p = K.additive_params(K.RUNS / dataset / "check" / "ADD-NORM" / "ADD-NORM.pt")
    X = ds.structure_counts().tocsr()
    sub = X[fit]
    rms = np.zeros(ds.n_struct)
    for j in range(ds.n_struct):
        col = sub.getcol(j)
        rr = col.nonzero()[0]
        if rr.size == 0:
            continue
        cc = np.asarray(col[rr].toarray()).ravel()
        x = cc / np.sqrt(np.maximum(ds.n_atoms[fit][rr].astype(float), 1.0))
        a = float(p["a"][j]); v = p["v"][j]; t = p["t"][j]
        rr2 = np.maximum(x[:, None] - t, 0.0) - np.maximum(-t, 0.0)
        f = a * x + (v * rr2).sum(axis=1)
        rms[j] = float(np.sqrt(np.mean(f ** 2)))
    rows = []
    for j in range(ds.n_struct):
        if j not in st.index:
            continue
        s = st.loc[j]
        if not bool(s["primary"]):
            continue
        if float(s["NORM_local_direction_agreement"]) < 0.8:
            continue
        rows.append({"column": int(j), "key": str(ds.keys[j]), "family": str(ds.family[j]),
                     "doc": int(doc[j]), "scaffold": int(scaf[j]), "recurrence": int(rec[j]),
                     "amp": float(s["NORM_amp_median"]),
                     "contrib_rms_fit": float(rms[j]),
                     "local_dir": float(s["NORM_local_direction_agreement"]),
                     "xstd": float(s["NORM_xfold_std_norm"])})
    if not rows:
        return []
    df = pd.DataFrame(rows)
    # Deterministic candidate rule (documented, no Test): primary support, not a
    # ubiquitous background structure, supported by real D_fit pair changes, then
    # rank by the actual D_fit contribution RMS; take the best of two distinct
    # COARSE families.  Amplitude and direction are the primary knowledge criteria;
    # support is a filter, not a score to be maximised.
    n_fit = int(len(fit))
    df = df[(df["doc"] <= 0.5 * n_fit) & (df["recurrence"] >= 20)]
    df = df.sort_values(["contrib_rms_fit", "amp", "column"], ascending=[False, False, True])
    chosen = []
    fams = set()
    for _, r in df.iterrows():
        if r["family"] in fams:
            continue
        fams.add(r["family"])
        chosen.append({**r.to_dict(),
                       "why": ("primary support, <=50% D_fit presence, >=20 real D_fit pair "
                               "changes; ranked by actual D_fit contribution RMS; one per family")})
        if len(chosen) == 2:
            break
    return chosen


def cases(dataset: str, budget: int) -> dict[str, Any]:
    ds = K.data(dataset, "main")
    dsc = K.data(dataset, "check")
    z = np.load(K.DATA / f"pair_eval_{dataset}_check_check.npz", allow_pickle=True)
    dec = {arm: np.load(K.DATA / f"decomp_{dataset}_check_check_{arm}.npz")
           for arm in ("ADD-NORM", "ADD-RAW")}
    models = models_for(dataset, "check")
    ga, gb = z["a_g"].astype(np.int64), z["b_g"].astype(np.int64)
    dy = z["dy"].astype(np.float64)
    ev = (dy != 0) if dataset == "hiv" else (np.abs(dy) >= 0.5)
    na, nb = dsc.n_atoms[ga], dsc.n_atoms[gb]
    same = na == nb
    keys = pair_key(ga, gb)
    sign = np.sign(dy)
    def corr(arm):
        dzz = z[f"dz_{arm}"].astype(np.float64)
        c = np.where(np.sign(dzz) == sign, 1.0, 0.0)
        return np.where(np.sign(dzz) == 0, 0.5, c)
    c = {a: corr(a) for a in ("ADD-NORM", "ADD-RAW", "MLP-NORM", "MLP-RAW",
                              "SIZE-ONLY", "XGB-NORM")}
    cats: list[tuple[str, np.ndarray]] = [
        ("NORM_wrong_RAW_right", ev & (c["ADD-NORM"] < 0.5) & (c["ADD-RAW"] > 0.5)),
        ("NORM_right_RAW_wrong", ev & (c["ADD-NORM"] > 0.5) & (c["ADD-RAW"] < 0.5)),
        ("both_ADD_fail_MLP_succeeds", ev & (c["ADD-NORM"] < 0.5) & (c["ADD-RAW"] < 0.5)
         & ((c["MLP-NORM"] > 0.5) | (c["MLP-RAW"] > 0.5))),
        ("all_models_fail", ev & (c["ADD-NORM"] < 0.5) & (c["ADD-RAW"] < 0.5)
         & (c["MLP-NORM"] < 0.5) & (c["MLP-RAW"] < 0.5) & (c["SIZE-ONLY"] < 0.5)
         & (c["XGB-NORM"] < 0.5)),
        ("same_size_pair", ev & same),
        ("different_size_pair", ev & (np.abs(nb - na) >= 2)),
    ]
    chosen: list[int] = []
    used: set[int] = set()
    picks = []
    cmap = {name: sel for name, sel in cats}
    order_names = (["NORM_wrong_RAW_right", "NORM_right_RAW_wrong",
                    "both_ADD_fail_MLP_succeeds", "all_models_fail"]
                   if budget >= 6 else
                   ["NORM_wrong_RAW_right", "both_ADD_fail_MLP_succeeds"])
    alloc = [(name, 1) for name in order_names]
    alloc += [("same_size_pair", 1), ("different_size_pair", 1)]
    for name, quota in alloc:
        sel = cmap[name]
        order = np.array(sorted(np.flatnonzero(sel), key=lambda i: (int(keys[i]), int(ga[i]), int(gb[i]))))
        take = 0
        for i in order:
            if int(i) in used:
                continue
            used.add(int(i)); chosen.append(int(i)); take += 1
            picks.append({"category": name, "pair_index": int(i)})
            if take >= quota:
                break
        if len(chosen) >= budget:
            break
    # fill deterministically if sparse
    if len(chosen) < budget:
        for i in np.array(sorted(np.flatnonzero(ev), key=lambda i: (int(keys[i]), int(ga[i]), int(gb[i])))):
            if int(i) not in used:
                used.add(int(i)); chosen.append(int(i)); picks.append({"category": "fill", "pair_index": int(i)})
            if len(chosen) >= budget:
                break
    smi = smiles(dataset)
    records = []
    Xc = dsc.structure_counts().tocsr()
    pairtab = np.load(K.DATA / f"pairs_{dataset}_check.npz", allow_pickle=True)
    for p in picks[:budget]:
        i = p["pair_index"]; a, b = int(ga[i]), int(gb[i])
        yA, yB = float(ds.y[a]), float(ds.y[b])
        # changed columns from integer counts
        nA = np.asarray(Xc.getrow(a).toarray()).ravel()
        nB = np.asarray(Xc.getrow(b).toarray()).ravel()
        changed = np.flatnonzero(nA != nB)
        contrib = dec["ADD-NORM"]["d_count"][i] + dec["ADD-NORM"]["d_norm"][i]
        top = changed[np.argsort(-np.abs(contrib[changed]))[:4]]
        top_structs = [{"column": int(j), "canonical_key": str(dsc.keys[j]),
                        "family": str(dsc.family[j]), "count_a": int(nA[j]),
                        "count_b": int(nB[j]), "delta_norm_contribution": float(contrib[j]),
                        "delta_count": float(dec["ADD-NORM"]["d_count"][i, j]),
                        "delta_norm_only": float(dec["ADD-NORM"]["d_norm"][i, j])}
                       for j in top]
        case = {"category": p["category"], "pair_index": int(i), "g_a": a, "g_b": b,
                "smiles_a": str(smi[a]), "smiles_b": str(smi[b]),
                "canonical_core": str(z["core"][i]),
                "frag_a": str(pairtab["a_frag"][i]),
                "frag_b": str(pairtab["b_frag"][i]),
                "frag_heavy_a": int(pairtab["a_frag_heavy"][i]),
                "frag_heavy_b": int(pairtab["b_frag_heavy"][i]),
                "attachment_a": int(pairtab["a_attach"][i]),
                "attachment_b": int(pairtab["b_attach"][i]),
                "cut_bond_a": int(pairtab["a_cut_bond"][i]),
                "cut_bond_b": int(pairtab["b_cut_bond"][i]),
                "n_atoms_a": int(na[i]), "n_atoms_b": int(nb[i]),
                "y_a": yA, "y_b": yB, "dy": float(yB - yA),
                "predictions": {f"z_{arm}": [float(models[arm][a]), float(models[arm][b])]
                                for arm in ("ADD-NORM", "ADD-RAW", "MLP-NORM", "MLP-RAW",
                                            "SIZE-ONLY", "XGB-NORM") if arm in models},
                "dz": {f"{arm}": float(z[f"dz_{arm}"][i]) for arm in models if f"dz_{arm}" in z},
                "correct": {arm: float(c[arm][i]) for arm in c},
                "decomposition": {
                    "ADD-NORM": {"d_size": float(dec["ADD-NORM"]["d_size"][i]),
                                 "d_count_sum": float(dec["ADD-NORM"]["d_count"][i].sum()),
                                 "d_norm_sum": float(dec["ADD-NORM"]["d_norm"][i].sum()),
                                 "dz_without_norm": float(dec["ADD-NORM"]["dz_without_norm"][i])},
                    "ADD-RAW": {"d_size": float(dec["ADD-RAW"]["d_size"][i]),
                                "d_count_sum": float(dec["ADD-RAW"]["d_count"][i].sum()),
                                "d_norm_sum": float(dec["ADD-RAW"]["d_norm"][i].sum())}},
                "top_changed_structures": top_structs}
        # competing explanations (descriptive, not causal)
        ex = []
        if c["SIZE-ONLY"][i] > 0.5:
            ex.append("size/size-correlated signal alone gets the direction")
        if (c["ADD-NORM"][i] < 0.5) and ((c["MLP-NORM"][i] > 0.5) or (c["MLP-RAW"][i] > 0.5)):
            ex.append("joint readout recovers a direction the additive sum misses (interaction or capacity)")
        if abs(case["decomposition"]["ADD-NORM"]["d_norm_sum"]) > abs(case["decomposition"]["ADD-NORM"]["d_count_sum"]):
            ex.append("norm-only contribution dominates this pair")
        if case["top_changed_structures"]:
            ex.append("multiple co-occurring structures change; single-column attribution is ambiguous")
        ex.append("label noise or unobserved experimental condition remains possible")
        case["competing_explanations"] = ex
        main_correct = max(c[a][i] for a in ("ADD-NORM", "ADD-RAW", "MLP-NORM", "MLP-RAW"))
        case["reading"] = ("At least one of the four main readouts recovers the direction on this "
                           "held-out pair; the model-level split, not a single structure, is the "
                           "readable object." if main_correct > 0.5 else
                           "None of the four main readouts recovers the direction on this held-out pair.")
        records.append(case)
    return {"n_available": int(ev.sum()), "cases": records}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=("hiv", "lipo"), required=True)
    ap.add_argument("--budget", type=int, default=8)
    args = ap.parse_args()
    d = args.dataset
    internal = K.internal()
    out: dict[str, Any] = {"round_id": K.ROUND_ID, "dataset": d,
                           "known_columns": {}, "new_candidates": []}
    # historical columns in MAIN vocabulary (aligned by the actual key, not the index)
    for col in KNOWN_MAIN:
        if col < K.data(d, "main").n_struct:
            out["known_columns"][str(col)] = profile(
                d, "main", col, np.concatenate([K.data(d, "main").rows["valid"],
                                                K.data(d, "main").rows["test"]]),
                "main", "ADD-NORM") if d == "hiv" else None
    if d == "hiv":
        out["known_columns"]["2811_raw"] = profile(
            "hiv", "main", 2811, np.concatenate([K.data("hiv", "main").rows["valid"],
                                                 K.data("hiv", "main").rows["test"]]),
            "main", "ADD-RAW")
        out["known_columns"]["2230_raw"] = profile(
            "hiv", "main", 2230, np.concatenate([K.data("hiv", "main").rows["valid"],
                                                 K.data("hiv", "main").rows["test"]]),
            "main", "ADD-RAW")
    if d == "hiv":
        # The historical MAIN-vocabulary columns and the CHECK vocabulary use different
        # key serialisations, so canonical-key lookup finds nothing.  Identity can still
        # be tested without labels by exact binary support over all 7,367 D_check molecules.
        main = K.data("hiv", "main"); chk = K.data("hiv", "check")
        idx = internal["hiv_check"]
        Xm = main.structure_counts().tocsr(); Xc = chk.structure_counts().tocsr()
        align = {}
        for col in (2811, 2230):
            sm = np.asarray(Xm[idx, col].todense()).ravel() > 0
            hits = []
            for j in range(chk.n_struct):
                sc = np.asarray(Xc[idx, j].todense()).ravel() > 0
                if np.array_equal(sm, sc):
                    hits.append(j)
            align[str(col)] = {
                "method": ("exact binary support identity over all 7,367 D_check molecules; "
                           "canonical keys are serialised differently in MAIN and CHECK, so "
                           "direct key lookup returned no hits"),
                "support_dcheck": int(sm.sum()),
                "exact_support_hits": [int(j) for j in hits],
                "profiles": {str(j): profile("hiv", "check", int(j), idx, "check", "ADD-NORM")
                             for j in hits},
                "stability": {str(j): {k: (float(v) if isinstance(v, (int, float, np.floating)) else v)
                                       for k, v in pd.read_csv(K.ANALYSIS / "function_stability_hiv.csv")
                                       .set_index("structure_column").loc[j].items()}
                              for j in hits if j in pd.read_csv(K.ANALYSIS / "function_stability_hiv.csv")
                              .set_index("structure_column").index}}
        out["historical_alignment"] = align
    cands = select_candidates(d)
    for c in cands:
        c["profile_check_norm"] = profile(d, "check", int(c["column"]),
                                          internal[f"{d}_check"], "check", "ADD-NORM")
        c["profile_check_raw"] = profile(d, "check", int(c["column"]),
                                         internal[f"{d}_check"], "check", "ADD-RAW")
        out["new_candidates"].append(c)
    out["cases"] = cases(d, args.budget)
    K.write_json(K.ANALYSIS / f"knowledge_candidates_{d}.json", out)
    # markdown case file
    lines = [f"# Knowledge cases — {d}", "",
             f"Held-out evaluation: D_check molecules; models are the D_fit-only `CHECK` arms.",
             "All endpoint records are the corrected ones (attachment atom and cut bond are original-molecule indices).", ""]
    for cs in out["cases"]["cases"]:
        lines += [f"## {cs['category']} — pair {cs['pair_index']} (graphs {cs['g_a']}, {cs['g_b']})", "",
                  f"- A: `{cs['smiles_a']}`  y={cs['y_a']}  N={cs['n_atoms_a']}",
                  f"- B: `{cs['smiles_b']}`  y={cs['y_b']}  N={cs['n_atoms_b']}",
                  f"- common core: `{cs['canonical_core']}`",
                  f"- replacement A: `{cs['frag_a']}` ({cs['frag_heavy_a']} heavy); B: `{cs['frag_b']}` ({cs['frag_heavy_b']} heavy)",
                  f"- attachment/cut bond: A atom {cs['attachment_a']} bond {cs['cut_bond_a']}; B atom {cs['attachment_b']} bond {cs['cut_bond_b']}",
                  f"- predictions: " + ", ".join(f"{k}={v[0]:.3f}/{v[1]:.3f}" for k, v in cs["predictions"].items()),
                  f"- direction correct: " + ", ".join(f"{k}={v:.2f}" for k, v in cs["correct"].items()),
                  f"- ADD-NORM decomposition: size {cs['decomposition']['ADD-NORM']['d_size']:.3f}, count {cs['decomposition']['ADD-NORM']['d_count_sum']:.3f}, norm {cs['decomposition']['ADD-NORM']['d_norm_sum']:.3f}",
                  f"- top changed structures:"]
        for s in cs["top_changed_structures"]:
            lines.append(f"    - col {s['column']} `{s['canonical_key']}` family {s['family']}: count {s['count_a']}→{s['count_b']}, Δcount {s['delta_count']:.3f}, Δnorm {s['delta_norm_only']:.3f}")
        lines += [f"- competing explanations: " + "; ".join(cs["competing_explanations"]),
                  f"- reading: {cs['reading']}", ""]
    if d == "hiv" and "historical_alignment" in out:
        lines += ["## Historical structure identity", "",
                  "The MAIN and CHECK vocabularies serialise canonical keys differently; direct key lookup gives zero hits. "
                  "The table below uses exact binary support over all 7,367 D_check molecules as a label-free identity test.", ""]
        for col, a in out["historical_alignment"].items():
            lines += [f"- MAIN col {col} (support {a['support_dcheck']}) -> CHECK columns {a['exact_support_hits']}"]
            for j, pr in a["profiles"].items():
                lines += [f"    - CHECK col {j}, family {pr['family']}, support {pr['support_eval_rows']}: groups {pr['groups']}"]
        lines += [""]
    lines += ["## Candidate structures", ""]
    for c in out["new_candidates"]:
        lines += [f"### {c['key']} (column {c['column']}, family {c['family']})", "",
                  f"- D_fit support {c['doc']} molecules / {c['scaffold']} scaffolds; pair recurrence {c['recurrence']}; NORM amplitude {c['amp']:.3f}; local direction agreement {c['local_dir']:.2f}.",
                  f"- D_check profile (NORM): {c['profile_check_norm']['groups']}",
                  f"- co-occurring structures: " + "; ".join(f"col {x['column']} r={x['presence_corr']:.2f}" for x in c['profile_check_norm']['cooccurrence'][:3]),
                  ""]
    (K.ANALYSIS / f"knowledge_cases_{d}.md").write_text("\n".join(lines) + "\n")
    print(f"[knowledge] {d} candidates={[c['column'] for c in cands]} cases={len(out['cases']['cases'])}", flush=True)


if __name__ == "__main__":
    main()
