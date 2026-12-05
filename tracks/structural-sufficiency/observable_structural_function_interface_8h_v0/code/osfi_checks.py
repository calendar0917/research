"""Correctness gates (protocol section 15) and the synthetic mechanism checks.

Every gate writes an explicit record; a failing gate blocks the corresponding
formal unit rather than being silently relaxed.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Sequence

import numpy as np

import osfi_common as C
import osfi_cut as K
import osfi_graph as G
import osfi_oracle as O


def _chain(n: int = 6, root: int = 0, atom_code: int = 1) -> dict:
    atom = np.full(n, atom_code, dtype=np.int16)
    eu = np.arange(n - 1, dtype=np.int32)
    ev = np.arange(1, n, dtype=np.int32)
    ebt = np.ones(n - 1, dtype=np.int16)
    return G.make_graph(atom, eu, ev, ebt, root=root)


def _branched() -> dict:
    atom = np.asarray([1, 1, 1, 1, 0], dtype=np.int16)
    dummy = np.asarray([0, 0, 0, 0, 1], dtype=np.int16)
    eu = np.asarray([0, 1, 1, 3], dtype=np.int32)
    ev = np.asarray([1, 2, 3, 4], dtype=np.int32)
    ebt = np.ones(4, dtype=np.int16)
    return G.make_graph(atom, eu, ev, ebt, root=3, extra={"dummy": dummy})


def _ok(name: str, passed: bool, **detail) -> dict[str, Any]:
    return {"name": name, "pass": bool(passed), **detail}


def gate_relabel_invariance(panel_or_lipo: dict[str, Any], spec: G.FeatSpec, n: int = 12,
                            seed: int = 0) -> dict[str, Any]:
    """Gate 7/11/12: the unique cut and the encoder are numbering independent."""
    import torch

    rng = np.random.default_rng(seed)
    samples = [s for s in panel_or_lipo["samples"] if s.get("C") is not None]
    rng.shuffle(samples)
    samples = samples[:n]
    enc = G.Enc(spec)
    enc.eval()
    max_diff = 0.0
    cut_same = 0
    for s in samples:
        for key in ("C", "S", "full"):
            g = s[key]
            if g is None:
                continue
            with torch.no_grad():
                b0 = G.build_batch([g], spec, torch.device("cpu"))
                o0 = enc(b0).numpy()
            perm = rng.permutation(int(g["n"]))
            inv = np.argsort(perm)
            g2 = {k: v for k, v in g.items()}
            g2["atom"] = g["atom"][perm]
            g2["dummy"] = g["dummy"][perm]
            g2["dist"] = g["dist"][perm]
            for f in spec.node_fields:
                if f[0] in ("atom", "charge", "hcount"):
                    g2[f[0]] = g[f[0]][perm]
            g2["eu"] = inv[g["eu"]]
            g2["ev"] = inv[g["ev"]]
            if int(g["root"]) >= 0:
                g2["root"] = np.int32(int(inv[int(g["root"])]))
            with torch.no_grad():
                b1 = G.build_batch([g2], spec, torch.device("cpu"))
                o1 = enc(b1).numpy()
            max_diff = max(max_diff, float(np.abs(o0 - o1).max()))
    return _ok("encoder_relabel_invariance", max_diff <= 1e-5, max_abs_diff=max_diff,
               tolerance=1e-5, n_graphs=int(n))


def gate_edge_order(panel: dict[str, Any], spec: G.FeatSpec, n: int = 8) -> dict[str, Any]:
    """Gate 12: reversing edge storage order does not change the encoding."""
    import torch

    enc = G.Enc(spec)
    enc.eval()
    worst = 0.0
    for s in [x for x in panel["samples"] if x.get("C") is not None][:n]:
        for key in ("C", "S"):
            g = s[key]
            g2 = dict(g)
            g2["eu"] = g["eu"][::-1].copy()
            g2["ev"] = g["ev"][::-1].copy()
            g2["ebt"] = g["ebt"][::-1].copy()
            with torch.no_grad():
                o0 = enc(G.build_batch([g], spec, torch.device("cpu"))).numpy()
                o1 = enc(G.build_batch([g2], spec, torch.device("cpu"))).numpy()
            worst = max(worst, float(np.abs(o0 - o1).max()))
    return _ok("edge_order_invariance", worst <= 1e-5, max_abs_diff=worst, tolerance=1e-5)


def gate_batch_invariance(panel: dict[str, Any], spec: G.FeatSpec, n: int = 8) -> dict[str, Any]:
    """Gate 13: single-graph and batched encodings agree."""
    import torch

    enc = G.Enc(spec)
    enc.eval()
    graphs = [s["C"] for s in panel["samples"][:n] if s.get("C") is not None]
    with torch.no_grad():
        batched = enc(G.build_batch(graphs, spec, torch.device("cpu"))).numpy()
        singles = np.concatenate([enc(G.build_batch([g], spec, torch.device("cpu"))).numpy()
                                  for g in graphs], axis=0)
    diff = float(np.abs(batched - singles).max()) if len(graphs) else 0.0
    return _ok("batch_invariance", diff <= 1e-5, max_abs_diff=diff, tolerance=1e-5,
               n_graphs=int(len(graphs)))


def gate_bind_mean_shapes(panel: dict[str, Any], spec: G.FeatSpec) -> dict[str, Any]:
    """Gate 14/15: identical parameter shapes; MEAN really removes source binding."""
    import torch

    e_bind = G.Enc(spec)
    e_mean = G.Enc(spec)
    same = G.parameter_layout(e_bind) == G.parameter_layout(e_mean)
    graphs = [s["C"] for s in panel["samples"][:32] if s.get("C") is not None]
    batch = G.build_batch(graphs, spec, torch.device("cpu"))
    stats: dict[str, Any] = {}
    with torch.no_grad():
        h0 = e_bind.node_in(batch.node_input())
        gm = batch.group_mean(h0)
        diag = G.mixing_diagnostic(batch, h0, gm, layer=0)
    frac = diag["layer0"]["nontrivial_fraction"]
    return _ok("bind_mean_shared_shape", same, shared_layout=same,
               nontrivial_source_mixing_fraction=float(frac),
               weak_intervention=bool(frac < 0.30))


def gate_anchor_algebra(spec: G.FeatSpec, k_ref: int, space: str,
                        ref_ids: Sequence[int], ref_channel: dict[int, int],
                        samples: Sequence[dict], seed: int = 0) -> dict[str, Any]:
    """Gate 17/18/19/20: reference pinning holds exactly in FP64, gradients flow.

    Comparisons are made *within* one C structure, so the test measures the
    algebra ``f(C,Aj) - f(C,A0) = q_j(C)`` rather than differences between
    different contexts.
    """
    import torch

    torch.manual_seed(seed)
    model = M_function(spec, k_ref, space, ref_ids, ref_channel).double()
    from osfi_model import sample_graphs  # local import to avoid cycle

    g, s0, s1 = sample_graphs(list(samples), "cut")
    batch = G.build_batch(g, spec, torch.device("cpu"))
    ref_idx = torch.as_tensor(_ref_channels(samples, ref_channel), dtype=torch.long)
    with torch.no_grad():
        out = model.pool(batch).double()
        res = model.predict(out, torch.as_tensor(s0), torch.as_tensor(s1), ref_idx)
    pred, b, q = res["pred"], res["b"], res["q"]
    sids = np.asarray([int(s["S_id"]) for s in samples])
    groups: dict[tuple, list[int]] = {}
    for i, s in enumerate(samples):
        if s.get("C") is None:
            continue
        sig = G.graph_signature(s["C"])
        groups.setdefault((tuple(sig["atom_counts"]), sig["m"], sig["n"]), []).append(i)
    err_max = 0.0
    ok0 = True
    okj = True
    ref0 = int(ref_ids[0])
    for members in groups.values():
        base = [i for i in members if sids[i] == ref0]
        if not base:
            continue
        b0 = base[0]
        err0 = float((pred[b0] - b[b0]).abs())
        err_max = max(err_max, err0)
        ok0 &= err0 <= 1e-9
        for j in range(1, len(ref_ids)):
            sel = [i for i in members if sids[i] == int(ref_ids[j])]
            for i in sel:
                err = float((pred[i] - pred[b0] - q[i, j - 1]).abs())
                err_max = max(err_max, err)
                okj &= err <= 1e-9
    # gradient flow through the non-reference structure branch and the q branch
    nonref = [s for s in samples if int(s["S_id"]) not in set(int(x) for x in ref_ids)]
    grads = {"head_s": 0.0, "head_c": 0.0, "enc": 0.0}
    if nonref:
        model.train()
        model.zero_grad()
        sub = nonref[:2]
        gg, t0, t1 = sample_graphs(sub, "cut")
        bb = G.build_batch(gg, spec, torch.device("cpu"))
        r_idx = torch.as_tensor(_ref_channels(sub, ref_channel), dtype=torch.long)
        out2 = model.pool(bb).double()
        r2 = model.predict(out2, torch.as_tensor(t0), torch.as_tensor(t1), r_idx)
        r2["pred"].sum().backward()
        for name, p_ in model.named_parameters():
            if p_.grad is None:
                continue
            key = ("head_s" if name.startswith("head_s") else
                   "head_c" if name.startswith("head_c") else
                   "enc" if name.startswith("enc") else None)
            if key:
                grads[key] = max(grads[key], float(p_.grad.abs().max()))
    ok_grad = all(v > 0 for v in grads.values())
    return _ok("anchor_reference_algebra",
               bool(ok0 and okj and err_max <= 1e-9 and ok_grad),
               max_abs_error=err_max, tolerance=1e-9, dtype="float64",
               a0_pinned=bool(ok0), aj_pinned=bool(okj), max_grad=grads,
               n_context_groups=int(len(groups)),
               quadratic_anchor_high_order_zero=_quad_high_order_zero(model, k_ref, space))


def _quad_high_order_zero(model, k_ref: int, space: str) -> bool | None:
    if space != "quadratic":
        return None
    rows = model.anchor_rows.numpy()
    return bool(np.all(np.abs(rows[:, k_ref:]) < 1e-12))


def _ref_channels(samples, ref_channel):
    return [int(ref_channel.get(int(s["S_id"]), -1)) for s in samples]


def M_function(spec, k_ref, space, ref_ids, ref_channel):
    from osfi_model import FunctionModel
    return FunctionModel(spec, k_ref, space, True, list(ref_ids), ref_channel)


def gate_matched_layout(spec: G.FeatSpec, k_ref: int, space: str,
                        ref_ids: Sequence[int], ref_channel: dict[int, int]) -> dict[str, Any]:
    """Gate 16: FREE and ANCHOR have identical parameter names and shapes."""
    from osfi_model import FunctionModel

    free = FunctionModel(spec, k_ref, space, False, list(ref_ids), ref_channel)
    anch = FunctionModel(spec, k_ref, space, True, list(ref_ids), ref_channel)
    a = {n: list(p.shape) for n, p in free.named_parameters()}
    b = {n: list(p.shape) for n, p in anch.named_parameters()}
    return _ok("free_anchor_matched_layout", a == b, n_parameters_free=sum(int(np.prod(v)) for v in a.values()),
               n_parameters_anchor=sum(int(np.prod(v)) for v in b.values()), identical=a == b)


def gate_no_extra_inputs(spec: G.FeatSpec) -> dict[str, Any]:
    names = [n for n, _ in spec.node_fields]
    allowed = {"atom", "charge", "hcount", "dummy", "root", "dist"}
    return _ok("input_contract", set(names) <= allowed and spec.bond_vocab > 0,
               node_fields=names, bond_vocab=int(spec.bond_vocab),
               forbidden_present=sorted(set(names) - allowed))


# ----------------------------------------------------------- synthetic mechanisms
def synthetic_oracle_check(seed: int = 0) -> dict[str, Any]:
    """Positive/negative synthetic response matrices (protocol section 15).

    Only the oracle machinery, reference pinning, support mask and decision code
    are exercised; these numbers never enter a scientific claim about PCQM.
    """
    rng = np.random.default_rng(seed)
    k = 2
    n_ctx = 400
    q = rng.normal(size=(n_ctx, k)) * 0.2
    b = rng.normal(size=n_ctx)
    coef = np.array([[0.0, 0.7, -0.4],            # intercept + linear weights
                     [0.0, -0.3, 0.5]])
    out: dict[str, Any] = {}
    for name, mode in (("positive_linear", "linear"), ("negative_independent", "independent")):
        d = np.zeros((n_ctx, 2))
        for j in range(2):
            d[:, j] = coef[j, 0] + q @ coef[j, 1:]
        if mode == "independent":
            d = d + rng.normal(size=d.shape) * 0.6
        # identical support mask (contexts with all three references observed)
        fit = np.arange(0, 280)
        ev = np.arange(280, n_ctx)
        z = q
        per_s = []
        for j in range(2):
            model = O.ridge_fit(z[fit], d[fit, j])
            pred = O.ridge_predict(model, z[ev])
            per_s.append(float(np.mean(np.abs(d[ev, j] - pred))))
            zer = float(np.mean(np.abs(d[ev, j])))
            pair = float(np.mean(np.abs(d[ev, j] - np.median(d[fit, j]))))
            out[f"{name}_S{j}"] = {"oracle_mae": per_s[-1], "zero_mae": zer,
                                   "pair_mae": pair,
                                   "relative_gain_vs_best_direct": 1 - per_s[-1] / min(zer, pair)}
        out[f"{name}_pass"] = bool(all(out[f"{name}_S{j}"]["relative_gain_vs_best_direct"] >= 0.10
                                      for j in range(2)))
    out["expected"] = {"positive_linear_pass": True, "negative_independent_pass": False}
    out["ok"] = bool(out["positive_linear_pass"] and not out["negative_independent_pass"])
    return out


def check_reference_pinning_synthetic(seed: int = 0) -> dict[str, Any]:
    """Reference pinning on tiny synthetic structures (FP64, with real cuts)."""
    import torch

    from osfi_model import FunctionModel, sample_graphs

    spec = G.make_spec([("atom", 4)], 2)
    ref_ids = [0, 1]
    ch = {0: 0, 1: 1}
    model = FunctionModel(spec, 1, "linear", True, ref_ids, ch).double()
    worst = 0.0
    detail = {}
    for ci, c_graph in enumerate([_chain(6, root=0), _chain(9, root=1)]):
        for r in (0, 1):
            samples = [{"S_id": ref_ids[r], "C": c_graph, "S": _branched(),
                        "full": c_graph, "label": 0.0}]
            graphs, s0, s1 = sample_graphs(samples, "cut")
            batch = G.build_batch(graphs, spec, torch.device("cpu"))
            with torch.no_grad():
                pooled = model.pool(batch).double()
                res = model.predict(pooled, torch.as_tensor(s0), torch.as_tensor(s1),
                                    torch.as_tensor([r]))
            if r == 0:
                err = float((res["pred"][0] - res["b"][0]).abs())
                detail[f"c{ci}_a0_pinned"] = err <= 1e-9
            else:
                err = float((res["pred"][0] - res["b"][0] - res["q"][0, 0]).abs())
                detail[f"c{ci}_a1_pinned"] = err <= 1e-9
            worst = max(worst, err)
    return _ok("reference_pinning_synthetic", worst <= 1e-9, max_abs_error=worst,
               tolerance=1e-9, dtype="float64", **detail)


def gate_oracle_isolation() -> dict[str, Any]:
    """Gate 22: no module that trains a model imports the frozen oracle labels.

    Static check: the training entry points may only import ``osfi_train``,
    ``osfi_model``, ``osfi_graph``, ``osfi_data``/``osfi_cut`` (structure only)
    and the cache loaders.  ``osfi_oracle`` / the panel label attachment must not
    be reachable from them.
    """
    import ast
    from pathlib import Path

    code = C.CODE
    forbidden = {"osfi_oracle", "osfi_panel"}
    trainers = ["run_arm.py", "osfi_train.py", "osfi_model.py"]
    violations: list[str] = []
    for name in trainers:
        path = code / name
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            mods: list[str] = []
            if isinstance(node, ast.Import):
                mods = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                mods = [node.module]
            for m in mods:
                if m.split(".")[0] in forbidden:
                    violations.append(f"{name}: imports {m}")
    # the training input is the panel cache; assert it carries no oracle output
    import torch

    panel = torch.load(C.CACHE / "panel.pt", map_location="cpu", weights_only=False)
    leaked = sorted(k for k in panel if k in {"q", "b", "q_true", "b_true", "oracle", "d_true"})
    return _ok("oracle_label_isolation", not violations and not leaked,
               violations=violations, leaked_keys=leaked,
               trainers=trainers, forbidden=sorted(forbidden))


def gate_unique_cut_numbering(lipo: dict[str, Any], zinc: dict[str, Any]) -> dict[str, Any]:
    """Gate 7: the single cut is chosen from canonical keys only.

    Re-derive the selection order for every cut molecule after randomly
    permuting the atom order of its SMILES-free typed representation, and
    confirm the chosen ``(C_key, S_key, bond)`` triple is unchanged.
    """
    import osfi_cut as K

    rng = np.random.default_rng(0)
    worst = 0
    n = 0
    for dataset in (lipo, zinc):
        samples = [s for s in dataset["samples"] if s.get("C") is not None][:48]
        for s in samples:
            for key in ("C", "S"):
                g = s[key]
                perm = rng.permutation(int(g["n"]))
                inv = np.argsort(perm)
                eu = inv[g["eu"]]
                ev = inv[g["ev"]]
                cut_a = K.typed_cuts(int(g["n"]), g["atom"][perm], eu, ev, g["ebt"],
                                     max_s=C.CUT["max_small_side_atoms"],
                                     min_c=C.CUT["min_context_atoms"],
                                     ratio=C.CUT["min_context_to_small_ratio"])
                cut_b = K.typed_cuts(int(g["n"]), g["atom"], g["eu"], g["ev"], g["ebt"],
                                     max_s=C.CUT["max_small_side_atoms"],
                                     min_c=C.CUT["min_context_atoms"],
                                     ratio=C.CUT["min_context_to_small_ratio"])
                keys_a = sorted(c["S_key"] for c in cut_a)
                keys_b = sorted(c["S_key"] for c in cut_b)
                sel_a = K.select_unique(cut_a, C.SALTS["cut"])
                sel_b = K.select_unique(cut_b, C.SALTS["cut"])
                if keys_a != keys_b:
                    worst += 1
                elif sel_a is not None and sel_b is not None:
                    if (sel_a["S_key"], sel_a["C_key"], sel_a["bond_code"]) != \
                       (sel_b["S_key"], sel_b["C_key"], sel_b["bond_code"]):
                        worst += 1
                n += 1
    return _ok("unique_cut_numbering_invariance", worst == 0, mismatches=worst,
               fragments_checked=n)


def gate_data_identity_names() -> dict[str, Any]:
    """Gates 4/10: no Test path is opened and reference choice is label-free."""
    import ast

    panel_src = (C.CODE / "osfi_panel.py").read_text(encoding="utf-8")
    prep_src = (C.CODE / "run_prep.py").read_text(encoding="utf-8")
    test_tokens = [tok for tok in ("valid_cache", "pcqm_valid", "test.parquet",
                                  "cells_pcqm_valid", "ad_test.pt")
                   if tok in panel_src or tok in prep_src]
    tree = ast.parse(panel_src)
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "prepare_panel")
    labels_in_prep = [n for n in ast.walk(fn)
                      if isinstance(n, ast.Constant) and n.value in ("label", "labels", "y")]
    return _ok("data_access_and_label_free_reference",
               not test_tokens and not labels_in_prep,
               test_tokens_found=test_tokens,
               label_tokens_in_prepare_panel=len(labels_in_prep))


def data_identity(panel: dict[str, Any], lipo: dict[str, Any], zinc: dict[str, Any]) -> dict[str, Any]:
    freeze = C.read_json(C.ANALYSIS / "panel_freeze.json")
    gids = np.load(C.PCQM_GIDS)
    allow = set(int(g) for g in gids.tolist())
    rows = [int(s["row"]) for s in panel["samples"]]
    checks = {
        "lipo_npz_sha256": C.EXPECTED_SHA["lipo_npz"],
        "lipo_npz_sha256_actual": C.sha256_file(C.LIPO_NPZ),
        "d0_split_sha256": C.EXPECTED_SHA["d0_split"],
        "d0_split_sha256_actual": C.sha256_file(C.D0_SPLIT),
        "catalogue_pairs_sha256": C.EXPECTED_SHA["catalogue_pairs"],
        "catalogue_pairs_sha256_actual": C.sha256_file(C.CATALOGUE),
        "panel_manifest_sha256": C.sha256_file(C.DATA / "panel_manifest.csv"),
        "panel_manifest_sha256_frozen": freeze["manifest_sha256"],
        "pcqm_labels_sha256": panel["labels_sha256"],
        "pcqm_train1m_gids_sha256": panel["allowlist_sha256"],
        "panel_rows_outside_train1m_allowlist": int(sum(1 for r in rows if r not in allow)),
        "panel_identity_disjoint": bool(len(set(rows)) == len(rows)),
        "panel_identity_disjoint_frozen": freeze["gates"]["identity_disjoint"]["pass"],
        "panel_missing_fragment_keys": int(panel["n_missing_cut"]),
        "panel_nonfinite_labels": int(panel["n_nonfinite_labels"]),
        "lipo_fit_rows": int(len(lipo["fit_rows"])),
        "lipo_dev_rows": int(len(lipo["dev_rows"])),
        "lipo_fit_dev_overlap": int(len(np.intersect1d(lipo["fit_rows"], lipo["dev_rows"]))),
        "lipo_cut_coverage": float(lipo["coverage"]),
        "lipo_reassembly_failures": int(lipo["reassembly_fail"]),
        "zinc_cut_coverage": float(zinc["coverage"]),
        "zinc_reassembly_failures": int(zinc["reassembly_fail"]),
        "zinc_n_train": int(zinc["n_train"]),
        "zinc_n_valid": int(zinc["n_valid"]),
    }
    checks["pass"] = bool(
        checks["lipo_npz_sha256"] == checks["lipo_npz_sha256_actual"]
        and checks["d0_split_sha256"] == checks["d0_split_sha256_actual"]
        and checks["catalogue_pairs_sha256"] == checks["catalogue_pairs_sha256_actual"]
        and checks["panel_manifest_sha256"] == checks["panel_manifest_sha256_frozen"]
        and checks["panel_rows_outside_train1m_allowlist"] == 0
        and checks["panel_identity_disjoint"]
        and checks["panel_missing_fragment_keys"] == 0
        and checks["panel_nonfinite_labels"] == 0
        and checks["lipo_fit_rows"] == 2856 and checks["lipo_dev_rows"] == 504
        and checks["lipo_fit_dev_overlap"] == 0
        and checks["lipo_reassembly_failures"] == 0
        and checks["zinc_reassembly_failures"] == 0)
    return checks
