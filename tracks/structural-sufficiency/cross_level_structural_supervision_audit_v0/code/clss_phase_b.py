"""CLSS-v0 Phase B/C: label attachment, cross-level metrics, cases, permutation."""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
from rdkit import Chem

import clss_common as C
import clss_labels as L


# ---------------------------------------------------------------------------
# data assembly
# ---------------------------------------------------------------------------

def _load_json(path: Path) -> Any:
    return C.read_json(path)


def _panel_data(tag: str, out: Path) -> dict[str, Any]:
    z = np.load(out / f"observations_{tag}.npz")
    phase_a = _load_json(out / f"phase_a_{tag}.json")
    panel = phase_a["panel"]
    return {
        "z": z,
        "phase_a": phase_a,
        "panel": panel,
        "obs": z["obs"],
        "parents": z["parents"],
        "hashes": z["hashes"],
        "panel_disjoint": z["panel_disjoint"],
        "matched_disjoint": z["matched_disjoint"],
        "matched_all": z["matched_all"],
        "case_idx": z["case_idx"],
        "matched": z["matched"].astype(bool),
        "matched_sensitivity": z["matched_sensitivity"].astype(bool),
        "obs_cut_ids": z["obs_cut_ids"] if "obs_cut_ids" in z.files else None,
    }


def _attach_pcqm_labels(cfg: dict[str, Any], tag: str, out: Path,
                        p: dict[str, Any]) -> dict[str, Any]:
    z = p["z"]
    panel = p["panel"]
    lib_n = int(panel["data_meta"]["n_identities"])
    anchor_ids = z["anchor_ids"].astype(np.int64)
    parent_ids = z["parent_ids"].astype(np.int64)
    anchor_ptr = z["anchor_row_ptr"].astype(np.int64)
    parent_ptr = z["parent_row_ptr"].astype(np.int64)
    anchor_rows = z["anchor_row_gids"].astype(np.int64)
    parent_rows = z["parent_row_gids"].astype(np.int64)
    mol_ids = np.concatenate([anchor_ids, parent_ids])
    lengths = np.concatenate([np.diff(anchor_ptr), np.diff(parent_ptr)])
    row_ptr = np.r_[0, np.cumsum(lengths)].astype(np.int64)
    row_gids = np.concatenate([anchor_rows, parent_rows])
    allowed = np.load(C.resolve(cfg["paths"]["pcqm_gids"]), mmap_mode="r")[:int(
        [x for x in cfg["datasets"]["pcqm"]["prefixes"] if x["tag"] == tag][0]["rows"]
    )].astype(np.int64)
    lab = L.load_pcqm_labels_selected(cfg, allowed, mol_ids, row_ptr, row_gids)
    nA = len(anchor_ids)
    label_by_lib = np.full(lib_n, np.nan, dtype=np.float64)
    nrows_by_lib = np.zeros(lib_n, dtype=np.int32)
    spread_by_lib = np.zeros(lib_n, dtype=np.float64)
    label_by_lib[anchor_ids] = lab["mol_label_median"][:nA]
    label_by_lib[parent_ids] = lab["mol_label_median"][nA:]
    nrows_by_lib[anchor_ids] = lab["mol_n_rows"][:nA]
    nrows_by_lib[parent_ids] = lab["mol_n_rows"][nA:]
    spread_by_lib[anchor_ids] = lab["mol_label_spread"][:nA]
    spread_by_lib[parent_ids] = lab["mol_label_spread"][nA:]
    return {
        "label_by_lib": label_by_lib,
        "nrows_by_lib": nrows_by_lib,
        "spread_by_lib": spread_by_lib,
        "label_summary": {**lab["summary"], "label_artifact": lab["label_artifact"]},
        "row_labels": lab,
        "lib_n": lib_n,
        "anchor_ids": anchor_ids,
        "parent_ids": parent_ids,
        "anchor_ptr": anchor_ptr,
        "parent_ptr": parent_ptr,
        "anchor_rows": anchor_rows,
        "parent_rows": parent_rows,
    }


def _values(obs: np.ndarray, parents: np.ndarray, idx: np.ndarray,
            label_by_lib: np.ndarray) -> dict[str, np.ndarray]:
    A = obs[idx, 2].astype(np.int64)
    B = obs[idx, 3].astype(np.int64)
    ma = parents[idx, 0].astype(np.int64)
    mb = parents[idx, 1].astype(np.int64)
    yA = label_by_lib[A]
    yB = label_by_lib[B]
    yGA = label_by_lib[ma]
    yGB = label_by_lib[mb]
    valid = np.isfinite(yA) & np.isfinite(yB) & np.isfinite(yGA) & np.isfinite(yGB)
    d0 = yB - yA
    dC = yGB - yGA
    return {
        "idx": idx, "A": A, "B": B, "G_A": ma, "G_B": mb,
        "yA": yA, "yB": yB, "yG_A": yGA, "yG_B": yGB,
        "valid": valid, "d0": d0, "dC": dC,
    }


def _pair_aggregate(obs: np.ndarray, parents: np.ndarray, idx: np.ndarray,
                    vals: dict[str, np.ndarray], lib_n: int) -> dict[str, Any]:
    valid = vals["valid"]
    use = idx[valid]
    if len(use) == 0:
        z = np.zeros(0, dtype=np.float64)
        return {
            "pair_A": np.zeros(0, dtype=np.int64), "pair_B": np.zeros(0, dtype=np.int64),
            "d0": z, "dC": z, "dC_iqr": z, "dC_min": z, "dC_max": z,
            "n_obs": np.zeros(0, dtype=np.int32), "n_env": np.zeros(0, dtype=np.int32),
            "n_rooted": np.zeros(0, dtype=np.int32), "sign_reversal_fraction": z,
            "n_pairs": 0, "n_observations": 0,
        }
    A = obs[use, 2].astype(np.int64)
    B = obs[use, 3].astype(np.int64)
    pair = A * lib_n + B
    d0 = vals["d0"][valid]
    dC = vals["dC"][valid]
    Cc = obs[use, 0].astype(np.int64)
    order = np.argsort(pair, kind="stable")
    ps = pair[order]
    d0s = d0[order]
    dCs = dC[order]
    Cs = Cc[order]
    starts = np.flatnonzero(np.r_[True, ps[1:] != ps[:-1]])
    ends = np.r_[starts[1:], len(ps)]
    pair_A = A[order][starts]
    pair_B = B[order][starts]
    d0_pair = d0s[starts]
    dC_pair = np.empty(len(starts), dtype=np.float64)
    dC_iqr = np.empty(len(starts), dtype=np.float64)
    dC_min = np.empty(len(starts), dtype=np.float64)
    dC_max = np.empty(len(starts), dtype=np.float64)
    n_obs = np.diff(np.r_[starts, len(ps)]).astype(np.int32)
    n_env = np.empty(len(starts), dtype=np.int32)
    n_rooted = np.empty(len(starts), dtype=np.int32)
    sign_rev = np.empty(len(starts), dtype=np.float64)
    for i, (s, e) in enumerate(zip(starts, ends)):
        x = dCs[s:e]
        dC_pair[i] = float(np.median(x))
        dC_iqr[i] = float(np.quantile(x, 0.75) - np.quantile(x, 0.25)) if len(x) > 1 else 0.0
        dC_min[i] = float(np.min(x))
        dC_max[i] = float(np.max(x))
        n_env[i] = int(len(np.unique(Cs[s:e])))
        # rooted replacement types in this pair
        rooted = np.unique(np.column_stack([obs[use[order[s:e]], 4], obs[use[order[s:e]], 5]]), axis=0)
        n_rooted[i] = int(len(rooted))
        med = dC_pair[i]
        nz = x[np.sign(x) != np.sign(med)] if med != 0 else np.zeros(0)
        sign_rev[i] = float(len(nz) / len(x)) if len(x) else 0.0
    return {
        "pair_A": pair_A, "pair_B": pair_B,
        "d0": d0_pair, "dC": dC_pair,
        "dC_iqr": dC_iqr, "dC_min": dC_min, "dC_max": dC_max,
        "n_obs": n_obs, "n_env": n_env, "n_rooted": n_rooted,
        "sign_reversal_fraction": sign_rev,
        "n_pairs": int(len(starts)),
        "n_observations": int(len(use)),
    }


def _sign_props(d0: np.ndarray, dC: np.ndarray) -> dict[str, Any]:
    d0 = np.asarray(d0, dtype=np.float64)
    dC = np.asarray(dC, dtype=np.float64)
    m = np.isfinite(d0) & np.isfinite(dC)
    d0, dC = d0[m], dC[m]
    return {
        "n": int(len(d0)),
        "d0_positive": int(np.sum(d0 > 0)),
        "d0_negative": int(np.sum(d0 < 0)),
        "d0_zero": int(np.sum(d0 == 0)),
        "dC_positive": int(np.sum(dC > 0)),
        "dC_negative": int(np.sum(dC < 0)),
        "dC_zero": int(np.sum(dC == 0)),
    }


def _large_near_zero(d0: np.ndarray, dC: np.ndarray,
                     sd0_ref: float | None = None,
                     sdC_ref: float | None = None) -> dict[str, Any]:
    d0 = np.asarray(d0, dtype=np.float64)
    dC = np.asarray(dC, dtype=np.float64)
    m = np.isfinite(d0) & np.isfinite(dC)
    d0, dC = d0[m], dC[m]
    sd0 = float(np.std(d0, ddof=0)) if sd0_ref is None else float(sd0_ref)
    sdC = float(np.std(dC, ddof=0)) if sdC_ref is None else float(sdC_ref)
    if sd0 == 0 or sdC == 0:
        return {"sd0": sd0, "sdC": sdC, "defined": False}
    large0 = np.abs(d0) >= 0.5 * sd0
    nearC = np.abs(dC) <= 0.1 * sdC
    largeC = np.abs(dC) >= 0.5 * sdC
    near0 = np.abs(d0) <= 0.1 * sd0
    return {
        "sd0": sd0, "sdC": sdC, "defined": True,
        "large_d0_near_zero_dC": int(np.sum(large0 & nearC)),
        "large_d0_near_zero_dC_fraction": float(np.mean(large0 & nearC)),
        "large_dC_near_zero_d0": int(np.sum(largeC & near0)),
        "large_dC_near_zero_d0_fraction": float(np.mean(largeC & near0)),
        "large_d0": int(np.sum(large0)),
        "large_dC": int(np.sum(largeC)),
        "near_zero_d0": int(np.sum(near0)),
        "near_zero_dC": int(np.sum(nearC)),
    }


def _metrics(d0: np.ndarray, dC: np.ndarray,
             sd0_ref: float | None = None, sdC_ref: float | None = None) -> dict[str, Any]:
    d0 = np.asarray(d0, dtype=np.float64)
    dC = np.asarray(dC, dtype=np.float64)
    m = np.isfinite(d0) & np.isfinite(dC)
    d0, dC = d0[m], dC[m]
    out: dict[str, Any] = {
        "n": int(len(d0)),
        "pearson": C.pearson(d0, dC),
        "spearman": C.spearman(d0, dC),
        "sign": C.sign_agreement(d0, dC),
        "sign_proportions": _sign_props(d0, dC),
        "zero_predictor": C.mae_rmse(np.zeros_like(dC), dC),
        "anchor_predictor": C.mae_rmse(d0, dC),
        "large_near_zero": _large_near_zero(d0, dC, sd0_ref, sdC_ref),
    }
    z = out["zero_predictor"]
    a = out["anchor_predictor"]
    if z.get("mae") is not None and a.get("mae") is not None:
        out["anchor_mae_improvement"] = float(z["mae"] - a["mae"])
        out["anchor_mae_improvement_relative"] = float((z["mae"] - a["mae"]) / z["mae"]) if z["mae"] else None
    else:
        out["anchor_mae_improvement"] = None
        out["anchor_mae_improvement_relative"] = None
    return out


def _environment_summary(pair: dict[str, Any], dC_global_sd: float) -> dict[str, Any]:
    n = pair["n_obs"]
    min_obs = 2
    sel = n >= min_obs
    if not np.any(sel):
        return {"n_pairs_with_ge2": 0}
    rng = pair["dC_max"][sel] - pair["dC_min"][sel]
    sign_rev = pair["sign_reversal_fraction"][sel]
    both_signs = (pair["dC_min"][sel] < 0) & (pair["dC_max"][sel] > 0)
    return {
        "n_pairs_with_ge2": int(sel.sum()),
        "n_pairs_with_ge5": int(np.sum(n >= 5)),
        "n_pairs_with_ge10": int(np.sum(n >= 10)),
        "range_quantiles": C.quantiles(rng.tolist()),
        "iqr_quantiles": C.quantiles(pair["dC_iqr"][sel].tolist()),
        "n_pairs_both_signs": int(both_signs.sum()),
        "fraction_pairs_both_signs": float(both_signs.mean()),
        "n_pairs_range_gt_global_sd": int(np.sum(rng > dC_global_sd)),
        "fraction_pairs_range_gt_global_sd": float(np.mean(rng > dC_global_sd)) if len(rng) else 0.0,
        "sign_reversal_fraction_quantiles": C.quantiles(sign_rev.tolist()),
        "max_range": float(rng.max()) if len(rng) else None,
    }


def _eta_squared(dC: np.ndarray, pair_key: np.ndarray) -> float | None:
    dC = np.asarray(dC, dtype=np.float64)
    m = np.isfinite(dC)
    dC = dC[m]
    pk = np.asarray(pair_key)[m]
    if len(dC) < 3:
        return None
    order = np.argsort(pk, kind="stable")
    pk_s = pk[order]
    d_s = dC[order]
    starts = np.flatnonzero(np.r_[True, pk_s[1:] != pk_s[:-1]])
    ends = np.r_[starts[1:], len(pk_s)]
    med = np.empty(len(starts), dtype=np.float64)
    for i, (s, e) in enumerate(zip(starts, ends)):
        med[i] = np.median(d_s[s:e])
    within = 0.0
    for i, (s, e) in enumerate(zip(starts, ends)):
        within += float(np.sum((d_s[s:e] - med[i]) ** 2))
    total = float(np.sum((d_s - np.mean(d_s)) ** 2))
    return 1.0 - within / total if total > 0 else None


def _bootstrap(d0: np.ndarray, dC: np.ndarray, n: int = 2000, seed: int = 0) -> dict[str, Any]:
    d0 = np.asarray(d0, dtype=np.float64)
    dC = np.asarray(dC, dtype=np.float64)
    m = np.isfinite(d0) & np.isfinite(dC)
    d0, dC = d0[m], dC[m]
    if len(d0) < 3:
        return {"n": int(len(d0)), "status": "TOO_FEW"}
    rng = np.random.default_rng(seed)
    sp = np.empty(n)
    pe = np.empty(n)
    sg = np.empty(n)
    imp = np.empty(n)
    for b in range(n):
        ix = rng.integers(0, len(d0), len(d0))
        a0, aC = d0[ix], dC[ix]
        sp[b] = C.spearman(a0, aC)
        pe[b] = C.pearson(a0, aC)
        sgv = C.sign_agreement(a0, aC)["agreement"]
        sg[b] = sgv if sgv is not None else np.nan
        z = np.mean(np.abs(aC))
        a = np.mean(np.abs(a0 - aC))
        imp[b] = z - a
    def q(x):
        x = x[np.isfinite(x)]
        return {"q025": float(np.quantile(x, 0.025)), "q50": float(np.quantile(x, 0.5)),
                "q975": float(np.quantile(x, 0.975)), "mean": float(np.mean(x)),
                "sd": float(np.std(x))} if len(x) else {}
    return {"n": int(len(d0)), "n_bootstrap": int(n), "spearman": q(sp),
            "pearson": q(pe), "sign_agreement": q(sg), "anchor_mae_improvement": q(imp),
            "seed": seed, "status": "OK"}


def _loo_spearman(d0: np.ndarray, dC: np.ndarray) -> dict[str, Any]:
    d0 = np.asarray(d0, dtype=np.float64)
    dC = np.asarray(dC, dtype=np.float64)
    m = np.isfinite(d0) & np.isfinite(dC)
    d0, dC = d0[m], dC[m]
    n = len(d0)
    if n < 4:
        return {"n": n, "status": "TOO_FEW"}
    vals = np.empty(n)
    for i in range(n):
        keep = np.ones(n, dtype=bool)
        keep[i] = False
        vals[i] = C.spearman(d0[keep], dC[keep])
    return {"n": n, "min": float(np.nanmin(vals)), "max": float(np.nanmax(vals)),
            "range": float(np.nanmax(vals) - np.nanmin(vals)),
            "n_negative": int(np.sum(vals < 0)), "n_positive": int(np.sum(vals > 0)),
            "values_quantiles": C.quantiles(vals.tolist())}


def _loo_pearson_exact(x: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    m = np.isfinite(x) & np.isfinite(y)
    x, y = x[m], y[m]
    n = len(x)
    if n < 4:
        return {"n": n, "status": "TOO_FEW"}
    sx, sy = x.sum(), y.sum()
    sxx, syy, sxy = (x * x).sum(), (y * y).sum(), (x * y).sum()
    vals = np.empty(n)
    for i in range(n):
        nn = n - 1
        ax, ay = sx - x[i], sy - y[i]
        axx, ayy, axy = sxx - x[i] * x[i], syy - y[i] * y[i], sxy - x[i] * y[i]
        cov = axy - ax * ay / nn
        vx = axx - ax * ax / nn
        vy = ayy - ay * ay / nn
        vals[i] = cov / np.sqrt(vx * vy) if vx > 0 and vy > 0 else np.nan
    return {"n": n, "min": float(np.nanmin(vals)), "max": float(np.nanmax(vals)),
            "range": float(np.nanmax(vals) - np.nanmin(vals)),
            "n_negative": int(np.sum(vals < 0)), "n_positive": int(np.sum(vals > 0)),
            "values_quantiles": C.quantiles(vals.tolist())}


def _loo_spearman_sampled(pair_d0: np.ndarray, pair_dC: np.ndarray,
                          hashes: np.ndarray, max_base: int = 2000) -> dict[str, Any]:
    pair_d0 = np.asarray(pair_d0, dtype=np.float64)
    pair_dC = np.asarray(pair_dC, dtype=np.float64)
    n = len(pair_d0)
    if n < 4:
        return {"n": n, "status": "TOO_FEW"}
    if n > max_base:
        order = np.argsort(hashes[:n], kind="stable")[:max_base]
    else:
        order = np.arange(n)
    base_x = pair_d0[order]
    base_y = pair_dC[order]
    vals = np.empty(len(order))
    for i in range(len(order)):
        keep = np.ones(len(order), dtype=bool)
        keep[i] = False
        vals[i] = C.spearman(base_x[keep], base_y[keep])
    return {"base_pairs": int(len(order)), "total_pairs": int(n),
            "min": float(np.nanmin(vals)), "max": float(np.nanmax(vals)),
            "range": float(np.nanmax(vals) - np.nanmin(vals)),
            "n_negative": int(np.sum(vals < 0)), "n_positive": int(np.sum(vals > 0)),
            "values_quantiles": C.quantiles(vals.tolist()), "sampled": bool(n > max_base)}


# ---------------------------------------------------------------------------
# cases
# ---------------------------------------------------------------------------

def _fragment_meta(s_key: str) -> dict[str, Any]:
    mol = Chem.MolFromSmiles(s_key)
    ds = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() == 0]
    d = ds[0]
    root = mol.GetAtomWithIdx(d).GetNeighbors()[0].GetIdx()
    return {"dummy_index": int(d), "root_index": int(root),
            "root_symbol": mol.GetAtomWithIdx(root).GetSymbol(),
            "root_chiral": str(mol.GetAtomWithIdx(root).GetChiralTag())}


def _lookup_C_keys(asset: Path, needed: list[int]) -> dict[int, str]:
    needed_set = set(int(x) for x in needed)
    out: dict[int, str] = {}
    pf = pq.ParquetFile(asset.with_suffix(".C.parquet"))
    offset = 0
    for batch in pf.iter_batches(batch_size=100_000, columns=["C_key"]):
        col = batch.column(0)
        for i in range(len(col)):
            if offset + i in needed_set:
                out[offset + i] = str(col[i].as_py())
        offset += len(col)
    return out


def _lookup_M_keys(asset: Path, needed: list[int]) -> dict[int, str]:
    needed_set = set(int(x) for x in needed)
    out: dict[int, str] = {}
    pf = pq.ParquetFile(asset.with_suffix(".M.parquet"))
    offset = 0
    for batch in pf.iter_batches(batch_size=100_000, columns=["mol_key"]):
        col = batch.column(0)
        for i in range(len(col)):
            if offset + i in needed_set:
                out[offset + i] = str(col[i].as_py())
        offset += len(col)
    return out


def _lookup_S_keys(asset: Path) -> list[str]:
    return [str(x) for x in pq.read_table(asset.with_suffix(".S.parquet"))["S_key"].to_pylist()]


def _raw_smiles_for_gids(cfg: dict[str, Any], tag: str, needed_gids: set[int]) -> dict[int, str]:
    prefixes = {x["tag"]: x for x in cfg["datasets"]["pcqm"]["prefixes"]}
    n_rows = int(prefixes[tag]["rows"])
    path = C.resolve(cfg["paths"]["pcqm_smiles"])
    out: dict[int, str] = {}
    # The line index is the prefix position, not the gid.
    gids = np.load(C.resolve(cfg["paths"]["pcqm_gids"]), mmap_mode="r")[:n_rows].astype(np.int64)
    with open(path, "r", encoding="utf-8") as f:
        for i in range(n_rows):
            line = f.readline()
            if not line:
                break
            gid = int(gids[i])
            if gid in needed_gids:
                out[gid] = json.loads(line)
    return out


def _case_record(cfg: dict[str, Any], tag: str, p: dict[str, Any],
                 lab: dict[str, Any], k: int,
                 c_keys: dict[int, str], s_keys: list[str],
                 m_keys: dict[int, str], raw_smiles: dict[int, str],
                 multi_port: set[int], pos_anchor: dict[int, int],
                 pos_parent: dict[int, int]) -> dict[str, Any]:
    obs = p["obs"]
    parents = p["parents"]
    A = int(obs[k, 2]); B = int(obs[k, 3])
    ma = int(parents[k, 0]); mb = int(parents[k, 1])
    SA = int(obs[k, 4]); SB = int(obs[k, 5])
    Cid = int(obs[k, 0]); b = int(obs[k, 1])
    label = lab["label_by_lib"]
    nrows = lab["nrows_by_lib"]
    spread = lab["spread_by_lib"]
    uniq_gids = lab["row_labels"]["unique_gids"]
    uniq_lab = lab["row_labels"]["unique_labels"]

    def mol_rows(mid: int, which: str) -> list[dict[str, Any]]:
        ids = lab["anchor_ids"] if which == "anchor" else lab["parent_ids"]
        ptr = lab["anchor_ptr"] if which == "anchor" else lab["parent_ptr"]
        rows = lab["anchor_rows"] if which == "anchor" else lab["parent_rows"]
        pos = (pos_anchor if which == "anchor" else pos_parent)[int(mid)]
        s, e = int(ptr[pos]), int(ptr[pos + 1])
        out = []
        for gj in range(s, e):
            gid = int(rows[gj])
            pos = int(np.searchsorted(uniq_gids, gid))
            y = (uniq_lab[pos] if pos < len(uniq_gids) and int(uniq_gids[pos]) == gid
                 else np.nan)
            out.append({"row_id": gid,
                        "label": float(y) if np.isfinite(y) else None,
                        "raw_smiles": raw_smiles.get(gid)})
        return out

    def frag(key: str) -> dict[str, Any]:
        try:
            return _fragment_meta(key)
        except Exception:
            return {}

    cut_a = int(p["obs_cut_ids"][k, 0]) if p["obs_cut_ids"] is not None else None
    cut_b = int(p["obs_cut_ids"][k, 1]) if p["obs_cut_ids"] is not None else None
    rows_a = mol_rows(A, "anchor")
    rows_b = mol_rows(B, "anchor")
    rows_ga = mol_rows(ma, "parent")
    rows_gb = mol_rows(mb, "parent")
    d0 = float(label[B] - label[A])
    dC = float(label[mb] - label[ma])
    return {
        "obs_index": int(k),
        "hash64": int(p["hashes"][k]),
        "exact_environment": {"C_id": Cid, "C_key": c_keys.get(Cid), "bond_type": b},
        "A": {"library_id": A, "canonical_smiles": m_keys.get(A),
              "label_median": float(label[A]), "n_rows": int(nrows[A]),
              "label_spread": float(spread[A]), "rows": rows_a,
              "representative_row_id": rows_a[0]["row_id"] if rows_a else None,
              "rooted_S_key": s_keys[SA], "S_fragment": frag(s_keys[SA]),
              "cut_id": cut_a},
        "B": {"library_id": B, "canonical_smiles": m_keys.get(B),
              "label_median": float(label[B]), "n_rows": int(nrows[B]),
              "label_spread": float(spread[B]), "rows": rows_b,
              "representative_row_id": rows_b[0]["row_id"] if rows_b else None,
              "rooted_S_key": s_keys[SB], "S_fragment": frag(s_keys[SB]),
              "cut_id": cut_b},
        "G_A": {"library_id": ma, "canonical_smiles": m_keys.get(ma),
                "label_median": float(label[ma]), "n_rows": int(nrows[ma]),
                "label_spread": float(spread[ma]), "rows": rows_ga,
                "representative_row_id": rows_ga[0]["row_id"] if rows_ga else None},
        "G_B": {"library_id": mb, "canonical_smiles": m_keys.get(mb),
                "label_median": float(label[mb]), "n_rows": int(nrows[mb]),
                "label_spread": float(spread[mb]), "rows": rows_gb,
                "representative_row_id": rows_gb[0]["row_id"] if rows_gb else None},
        "d0": d0, "dC": dC,
        "matched_primary": bool(p["matched"][k]),
        "matched_halogen_sensitivity": bool(p["matched_sensitivity"][k]),
        "multi_port": bool(A in multi_port or B in multi_port),
        "duplicate_labels": bool(nrows[A] > 1 or nrows[B] > 1 or nrows[ma] > 1 or nrows[mb] > 1),
    }


def build_cases(cfg: dict[str, Any], tag: str, out: Path,
                p: dict[str, Any], lab: dict[str, Any]) -> dict[str, Any]:
    phase_a = p["phase_a"]
    support = phase_a["support"]
    if not support.get("main_support_ok"):
        return {"status": "NOT_EXECUTED_INSUFFICIENT_SUPPORT",
                "support_status": support.get("support_status")}
    obs = p["obs"]
    parents = p["parents"]
    lib_n = lab["lib_n"]
    v_all = _values(obs, parents, np.arange(len(obs), dtype=np.int64), lab["label_by_lib"])
    pair = _pair_aggregate(obs, parents, np.arange(len(obs), dtype=np.int64), v_all, lib_n)
    v_pd = _values(obs, parents, p["panel_disjoint"], lab["label_by_lib"])
    pd_valid = p["panel_disjoint"][v_pd["valid"]]
    d0_pd = v_pd["d0"][v_pd["valid"]]
    dC_pd = v_pd["dC"][v_pd["valid"]]
    hashes_pd = p["hashes"][pd_valid]
    order_pd = np.argsort(hashes_pd, kind="stable")
    pd_sorted = pd_valid[order_pd]
    d0_sorted = d0_pd[order_pd]
    dC_sorted = dC_pd[order_pd]
    consistent = []
    opposite = []
    for k, a, b in zip(pd_sorted.tolist(), d0_sorted.tolist(), dC_sorted.tolist()):
        if a == 0 or b == 0:
            continue
        if a * b > 0 and len(consistent) < 5:
            consistent.append(int(k))
        elif a * b < 0 and len(opposite) < 5:
            opposite.append(int(k))
    # environment variation
    A = obs[:, 2].astype(np.int64); B = obs[:, 3].astype(np.int64)
    pk = A * lib_n + B
    pair_hash = np.full(pair["n_pairs"], np.iinfo(np.uint64).max, dtype=np.uint64)
    order = np.argsort(pk, kind="stable")
    ps = pk[order]
    starts = np.flatnonzero(np.r_[True, ps[1:] != ps[:-1]])
    ends = np.r_[starts[1:], len(ps)]
    for i, (s, e) in enumerate(zip(starts, ends)):
        pair_hash[i] = p["hashes"][order[s:e]].min()
    sel = pair["n_obs"] >= 2
    cand = np.flatnonzero(sel)
    if len(cand):
        rng = pair["dC_max"][cand] - pair["dC_min"][cand]
        sort = np.lexsort((pair_hash[cand], -rng))
        cand = cand[sort][:5]
    env_cases = []
    env_examples: list[tuple[int, int]] = []
    for i in cand.tolist():
        pa, pb = int(pair["pair_A"][i]), int(pair["pair_B"][i])
        mask = (A == pa) & (B == pb)
        block = np.flatnonzero(mask)
        block = block[np.argsort(p["hashes"][block], kind="stable")]
        dcs = pair["dC"][i]
        lo = block[np.argmin(v_all["dC"][block])]
        hi = block[np.argmax(v_all["dC"][block])]
        env_cases.append({
            "pair_A": pa, "pair_B": pb,
            "n_observations": int(pair["n_obs"][i]),
            "n_environments": int(pair["n_env"][i]),
            "dC_median": float(pair["dC"][i]),
            "dC_min": float(pair["dC_min"][i]),
            "dC_max": float(pair["dC_max"][i]),
            "dC_range": float(pair["dC_max"][i] - pair["dC_min"][i]),
            "example_min_obs": int(lo),
            "example_max_obs": int(hi),
        })
        env_examples.append((int(lo), int(hi)))
    main_idx = p["case_idx"]
    # Post-hoc descriptive supplement (not part of the frozen main 10):
    # first five MATCHED-DISJOINT observations by the fixed hash.
    v_md = _values(obs, parents, p["matched_disjoint"], lab["label_by_lib"])
    md_valid = p["matched_disjoint"][v_md["valid"]]
    md_sorted = md_valid[np.argsort(p["hashes"][md_valid], kind="stable")]
    matched_examples = [int(k) for k in md_sorted[:5].tolist()]
    all_idx = (list(main_idx.tolist()) + consistent + opposite
               + [x for pair_ in env_examples for x in pair_]
               + matched_examples)
    all_idx = list(dict.fromkeys(all_idx))
    needed_c = sorted({int(obs[k, 0]) for k in all_idx})
    prefixes = {x["tag"]: x for x in cfg["datasets"]["pcqm"]["prefixes"]}
    asset = C.resolve(cfg["paths"][prefixes[tag]["asset"]])
    c_keys = _lookup_C_keys(asset, needed_c)
    s_keys = _lookup_S_keys(asset)
    needed_mol = set()
    for k in all_idx:
        needed_mol.add(int(obs[k, 2])); needed_mol.add(int(obs[k, 3]))
        needed_mol.add(int(parents[k, 0])); needed_mol.add(int(parents[k, 1]))
    m_keys = _lookup_M_keys(asset, sorted(needed_mol))
    # row gids for all case molecules
    pos_anchor = {int(m): i for i, m in enumerate(lab["anchor_ids"].tolist())}
    pos_parent = {int(m): i for i, m in enumerate(lab["parent_ids"].tolist())}
    needed_gids = set()
    for mid in needed_mol:
        if int(mid) in pos_anchor:
            i = pos_anchor[int(mid)]
            needed_gids.update(lab["anchor_rows"][lab["anchor_ptr"][i]:lab["anchor_ptr"][i + 1]].tolist())
        elif int(mid) in pos_parent:
            i = pos_parent[int(mid)]
            needed_gids.update(lab["parent_rows"][lab["parent_ptr"][i]:lab["parent_ptr"][i + 1]].tolist())
    raw = _raw_smiles_for_gids(cfg, tag, {int(x) for x in needed_gids})
    multi_port = _find_multi_port(obs)

    def rec(k: int) -> dict[str, Any]:
        return _case_record(cfg, tag, p, lab, int(k), c_keys, s_keys, m_keys, raw,
                            multi_port, pos_anchor, pos_parent)

    return {
        "status": "EXECUTED",
        "tag": tag,
        "main_cases": [rec(int(k)) for k in main_idx.tolist()],
        "descriptive": {
            "consistent_direction": [rec(int(k)) for k in consistent],
            "opposite_direction": [rec(int(k)) for k in opposite],
            "environment_variation": {
                "selection_rule": "top 5 anchor pairs by dC range (desc), hash tie-break; examples are min/max dC observations",
                "pairs": env_cases,
                "examples": [[rec(int(lo)), rec(int(hi))] for lo, hi in env_examples],
            },
        },
        "supplementary_matched_examples": {
            "selection_rule": "post-hoc descriptive: first 5 MATCHED-DISJOINT observations by fixed hash; not used for the decision and not part of the frozen main 10",
            "n": len(matched_examples),
            "cases": [rec(int(k)) for k in matched_examples],
        },
        "note": "Cases are descriptive only and do not replace the panel statistics; no chemical mechanism is claimed.",
    }


def _find_multi_port(obs: np.ndarray) -> set[int]:
    A = obs[:, 2].astype(np.int64)
    B = obs[:, 3].astype(np.int64)
    SA = obs[:, 4].astype(np.int64)
    SB = obs[:, 5].astype(np.int64)
    d: dict[int, set[int]] = defaultdict(set)
    for a, s in zip(A, SA):
        d[int(a)].add(int(s))
    for b, s in zip(B, SB):
        d[int(b)].add(int(s))
    return {a for a, s in d.items() if len(s) > 1}


# ---------------------------------------------------------------------------
# main per-tag run
# ---------------------------------------------------------------------------

def run_tag(cfg: dict[str, Any], tag: str, out: Path, do_cases: bool = False) -> dict[str, Any]:
    t0 = time.perf_counter()
    cpu0 = time.process_time()
    p = _panel_data(tag, out)
    phase_a = p["phase_a"]
    support = phase_a["support"]
    if not support.get("main_support_ok"):
        return {
            "status": "NOT_EXECUTED_INSUFFICIENT_SUPPORT",
            "support_status": support.get("support_status"),
            "reason": "main_support_ok is false; Phase B/C not executed for this dataset",
        }
    lab = _attach_pcqm_labels(cfg, tag, out, p)
    obs = p["obs"]
    parents = p["parents"]
    lib_n = lab["lib_n"]
    # observation-level values for all, panel-disjoint and matched-disjoint
    all_idx = np.arange(len(obs), dtype=np.int64)
    v_all = _values(obs, parents, all_idx, lab["label_by_lib"])
    v_pd = _values(obs, parents, p["panel_disjoint"], lab["label_by_lib"])
    v_md = _values(obs, parents, p["matched_disjoint"], lab["label_by_lib"])
    v_ma = _values(obs, parents, p["matched_all"], lab["label_by_lib"])
    # pair aggregates
    pair = _pair_aggregate(obs, parents, all_idx, v_all, lib_n)
    pair_pd = _pair_aggregate(obs, parents, p["panel_disjoint"], v_pd, lib_n)
    pair_md = _pair_aggregate(obs, parents, p["matched_disjoint"], v_md, lib_n)
    pair_ma = _pair_aggregate(obs, parents, p["matched_all"], v_ma, lib_n)
    # pair hashes for LOO / one-env selection: minimum observation hash per pair
    pair_hash = np.full(pair["n_pairs"], np.iinfo(np.uint64).max, dtype=np.uint64)
    A = obs[:, 2].astype(np.int64); B = obs[:, 3].astype(np.int64)
    pk = A * lib_n + B
    order = np.argsort(pk, kind="stable")
    ps = pk[order]
    starts = np.flatnonzero(np.r_[True, ps[1:] != ps[:-1]])
    ends = np.r_[starts[1:], len(ps)]
    for i, (s, e) in enumerate(zip(starts, ends)):
        pair_hash[i] = p["hashes"][order[s:e]].min()
    # main blocks
    result: dict[str, Any] = {
        "status": "EXECUTED",
        "tag": tag,
        "label_units": cfg["datasets"]["pcqm"]["label_units"],
        "label_support": lab["label_summary"],
        "support": {k: support[k] for k in (
            "n_anchor_pairs", "n_rooted_replacement_types", "n_exact_environments",
            "panel_all_size", "panel_disjoint_size", "matched_all_size",
            "matched_disjoint_size", "main_support_ok", "matched_support_ok",
            "support_status", "anchor_library_size", "parent_library_size")},
        "panels": {},
        "environment": {},
        "eta_squared": {},
        "checks": {},
    }
    # PANEL-ALL observation and pair equal
    result["panels"]["panel_all_observation_equal"] = _metrics(
        v_all["d0"][v_all["valid"]], v_all["dC"][v_all["valid"]],
        sd0_ref=float(np.std(pair["d0"])), sdC_ref=float(np.std(v_all["dC"][v_all["valid"]]))
    )
    result["panels"]["panel_all_pair_equal"] = _metrics(
        pair["d0"], pair["dC"], sd0_ref=float(np.std(pair["d0"])), sdC_ref=float(np.std(pair["dC"]))
    )
    result["panels"]["panel_disjoint"] = _metrics(
        v_pd["d0"][v_pd["valid"]], v_pd["dC"][v_pd["valid"]],
        sd0_ref=float(np.std(pair_pd["d0"])) if pair_pd["n_pairs"] else None,
        sdC_ref=float(np.std(v_pd["dC"][v_pd["valid"]]))
    )
    if pair_md["n_pairs"]:
        result["panels"]["matched_disjoint"] = _metrics(
            v_md["d0"][v_md["valid"]], v_md["dC"][v_md["valid"]],
            sd0_ref=float(np.std(pair_md["d0"])),
            sdC_ref=float(np.std(v_md["dC"][v_md["valid"]]))
        )
    else:
        result["panels"]["matched_disjoint"] = {"n": 0, "status": "EMPTY"}
    if pair_ma["n_pairs"]:
        result["panels"]["matched_all_pair_equal"] = _metrics(
            pair_ma["d0"], pair_ma["dC"],
            sd0_ref=float(np.std(pair_ma["d0"])), sdC_ref=float(np.std(pair_ma["dC"]))
        )
    else:
        result["panels"]["matched_all_pair_equal"] = {"n": 0, "status": "EMPTY"}
    # matched sensitivity (halogen grouped) uses the frozen matched_sensitivity mask
    v_ms = _values(obs, parents, np.flatnonzero(p["matched_sensitivity"]), lab["label_by_lib"])
    pair_ms = _pair_aggregate(obs, parents, np.flatnonzero(p["matched_sensitivity"]), v_ms, lib_n)
    result["panels"]["matched_halogen_sensitivity"] = _metrics(
        v_ms["d0"][v_ms["valid"]], v_ms["dC"][v_ms["valid"]]
    ) if len(v_ms["valid"]) else {"n": 0, "status": "EMPTY"}
    # environment dependence
    dC_all = v_all["dC"][v_all["valid"]]
    sdC_all = float(np.std(dC_all)) if len(dC_all) else 0.0
    env = _environment_summary(pair, sdC_all)
    env["eta_squared_pair_median"] = _eta_squared(dC_all, pk[v_all["valid"]])
    result["environment"] = env
    result["eta_squared"] = {
        "panel_all": env.get("eta_squared_pair_median"),
    }
    # pair-level summaries of n_env / n_rooted
    result["pair_support"] = {
        "n_pairs": int(pair["n_pairs"]),
        "n_obs_per_pair": C.quantiles(pair["n_obs"].tolist()),
        "n_env_per_pair": C.quantiles(pair["n_env"].tolist()),
        "n_rooted_types_per_pair": C.quantiles(pair["n_rooted"].tolist()),
        "pairs_with_ge2_env": int(np.sum(pair["n_env"] >= 2)),
        "pairs_with_ge2_rooted": int(np.sum(pair["n_rooted"] >= 2)),
    }
    # bootstrap
    boot_pd = _bootstrap(v_pd["d0"][v_pd["valid"]], v_pd["dC"][v_pd["valid"]],
                         n=int(cfg["bootstrap"]["n"]), seed=int(cfg["bootstrap"]["seed"]))
    boot_md = _bootstrap(v_md["d0"][v_md["valid"]], v_md["dC"][v_md["valid"]],
                         n=int(cfg["bootstrap"]["n"]), seed=int(cfg["bootstrap"]["seed"]))
    result["bootstrap"] = {"panel_disjoint": boot_pd, "matched_disjoint": boot_md}
    # LOO and robustness on pair-disjoint
    result["robustness"] = {
        "panel_disjoint_loo_spearman": _loo_spearman(
            v_pd["d0"][v_pd["valid"]], v_pd["dC"][v_pd["valid"]]),
        "matched_disjoint_loo_spearman": _loo_spearman(
            v_md["d0"][v_md["valid"]], v_md["dC"][v_md["valid"]]),
        "panel_all_pair_loo_pearson_exact": _loo_pearson_exact(pair["d0"], pair["dC"]),
        "panel_all_pair_loo_spearman_sampled": _loo_spearman_sampled(
            pair["d0"], pair["dC"], pair_hash),
    }
    # remove highest-frequency anchor
    freq = np.bincount(np.concatenate([A, B]), minlength=lib_n)
    top_anchor = int(np.argmax(freq))
    keep_obs = (A != top_anchor) & (B != top_anchor)
    pd_keep = keep_obs[p["panel_disjoint"]]
    md_keep = keep_obs[p["matched_disjoint"]]
    v_pd_keep = _values(obs, parents, p["panel_disjoint"][pd_keep], lab["label_by_lib"])
    v_md_keep = _values(obs, parents, p["matched_disjoint"][md_keep], lab["label_by_lib"])
    result["robustness"]["remove_top_anchor"] = {
        "top_anchor_library_id": top_anchor,
        "top_anchor_smiles": phase_a["panel"]["anchor_table"][0]["canonical_smiles"] if False else _anchor_smiles(phase_a, top_anchor),
        "top_anchor_occurrences": int(freq[top_anchor]),
        "fraction_observations_removed": float(1.0 - keep_obs.mean()),
        "panel_disjoint_after": _metrics(v_pd_keep["d0"][v_pd_keep["valid"]],
                                         v_pd_keep["dC"][v_pd_keep["valid"]])
        if np.any(v_pd_keep["valid"]) else {"n": 0},
        "matched_disjoint_after": _metrics(v_md_keep["d0"][v_md_keep["valid"]],
                                            v_md_keep["dC"][v_md_keep["valid"]])
        if np.any(v_md_keep["valid"]) else {"n": 0},
    }
    # one fixed-hash environment per pair
    one_env_idx = _one_env_per_pair(pair, pk, order, starts, ends, p["hashes"])
    v_one = _values(obs, parents, one_env_idx, lab["label_by_lib"])
    pair_one = _pair_aggregate(obs, parents, one_env_idx, v_one, lib_n)
    result["robustness"]["one_hash_environment_per_pair"] = _metrics(
        v_one["d0"][v_one["valid"]], v_one["dC"][v_one["valid"]])
    # no duplicate identities
    dup = (lab["nrows_by_lib"][A] > 1) | (lab["nrows_by_lib"][B] > 1) | \
          (lab["nrows_by_lib"][parents[:, 0]] > 1) | (lab["nrows_by_lib"][parents[:, 1]] > 1)
    v_nd = _values(obs, parents, np.flatnonzero(~dup), lab["label_by_lib"])
    result["robustness"]["no_duplicate_identity"] = _metrics(
        v_nd["d0"][v_nd["valid"]], v_nd["dC"][v_nd["valid"]])
    result["robustness"]["no_duplicate_identity_n_obs"] = int((~dup).sum())
    # checks
    result["checks"] = {
        "n_observations_all": int(len(obs)),
        "n_valid_all": int(v_all["valid"].sum()),
        "n_valid_panel_disjoint": int(v_pd["valid"].sum()),
        "n_valid_matched_disjoint": int(v_md["valid"].sum()),
        "n_valid_matched_all": int(v_ma["valid"].sum()),
        "n_invalid_all": int((~v_all["valid"]).sum()),
        "all_panel_molecules_labeled": bool(v_all["valid"].all()),
        "label_artifact": lab["label_summary"]["label_artifact"],
        "phase_a_checks_passed": bool(phase_a["identity"].get("checks_passed")),
        "phase_a_config_sha256": phase_a["panel"]["config_sha256"],
        "phase_a_observations_sha256": phase_a["panel"].get("observations_sha256"),
    }
    if do_cases:
        result["cases"] = build_cases(cfg, tag, out, p, lab)
    result["elapsed_seconds"] = round(time.perf_counter() - t0, 2)
    result["cpu_seconds"] = round(time.process_time() - cpu0, 2)
    result["peak_rss_mb"] = C.peak_rss_mb()
    return result


def _anchor_smiles(phase_a: dict[str, Any], anchor_id: int) -> str:
    for row in phase_a["panel"]["anchor_table"]:
        if int(row["anchor_id"]) == int(anchor_id):
            return row["canonical_smiles"]
    return ""


def _one_env_per_pair(pair: dict[str, Any], pk: np.ndarray, order: np.ndarray,
                      starts: np.ndarray, ends: np.ndarray,
                      hashes: np.ndarray) -> np.ndarray:
    out = np.empty(len(starts), dtype=np.int64)
    for i, (s, e) in enumerate(zip(starts, ends)):
        block = order[s:e]
        j = block[np.argmin(hashes[block])]
        out[i] = int(j)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--cases", action="store_true")
    args = ap.parse_args()
    cfg = C.load_config()
    out = C.resolve(args.out) if args.out else C.track_dir() / "analysis"
    result = run_tag(cfg, args.tag, out, do_cases=args.cases)
    C.json_dump(out / f"phase_b_{args.tag}.json", result)
    if "cases" in result:
        C.json_dump(out / f"cases_{args.tag}.json", result["cases"])
    print(json.dumps({"tag": args.tag, "status": result.get("status"),
                      "support": result.get("support", {}).get("support_status")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
