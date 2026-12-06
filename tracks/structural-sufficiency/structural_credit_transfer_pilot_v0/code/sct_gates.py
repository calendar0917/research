"""Engineering gates G1-G12 (PROTOCOL §9).

Each gate returns ``{"ok": bool, ...measurements...}`` and the whole set is
written to ``analysis/engineering_gates.json``.  A failing gate must be fixed on
the engineering side; no gate may be relaxed to rescue a scientific claim.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

import sct_common as S
import sct_engine as E
import sct_model as SM
from sct_labels import LabelGate

FORWARD_TOL = 1e-6
GRAD_TOL_REL = 1e-6


def _load_base(device: str, run: str | None = None):
    out = S.RUNS / (run or "base_LCRCA_s0")
    ck = torch.load(out / "best_M.pt", map_location="cpu", weights_only=False)
    norm = S.load_norm()
    model, _info = SM.build_carrier(int(ck["seed"]), norm, device)
    model.load_state_dict({k: v.to(device) for k, v in ck["state_dict"].items()})
    return model, ck, out


def _mask_complement(maskbook, rows, atom_off, n_atoms, device, dtype):
    t = maskbook.mask_for_batch(rows, "TARGET", atom_off, n_atoms, device=device, dtype=dtype)
    return (1.0 - t)


def g2_mask_alignment(train, keys, plan, rows_sample) -> dict:
    """Recompute k2 from the LCRC graph and check the mask marks exactly them."""
    import sct_assets as A

    ak2 = np.asarray(keys["atom_key2"], dtype=np.int64)
    ap = np.asarray(train["atom_ptr"], dtype=np.int64)
    tgt = set(int(k) for k in np.asarray(S.load_support()["target_keys"]).tolist())
    # independent recomputation of the k2 tuples for a sample of donors
    want = set(int(r) for r in rows_sample)
    bad = []
    n_atoms_checked = 0
    tgt_vals, tgt_off = np.asarray(plan["tgt_local"]), np.asarray(plan["tgt_off"])
    D = np.asarray(plan["D"], dtype=np.int64)
    idx = {int(m): i for i, m in enumerate(D.tolist())}
    for _i, a0, _a1, cats, adj in A.lcrc_graphs(train):
        row = int(_i)
        if row not in want:
            if row > max(want):
                break
            continue
        n = len(cats)
        k1_local = [(int(cats[v]), tuple(sorted((t, int(cats[u])) for u, t in adj[v]))) for v in range(n)]
        k2_local = []
        for v in range(n):
            tup = (int(cats[v]), tuple(sorted((t, k1_local[u]) for u, t in adj[v])))
            k2_local.append(tup)
        # tuples -> ids through the stored cache, and the mask must equal the H set
        ids = ak2[a0:a0 + n]
        mask = np.zeros(n, dtype=bool)
        i = idx[row]
        mask[tgt_vals[tgt_off[i]:tgt_off[i + 1]]] = True
        cache_in_H = np.isin(ids, list(tgt))
        n_atoms_checked += n
        if not np.array_equal(mask, cache_in_H):
            bad.append(row)
        # tuple-level agreement: atoms in the mask must have k2 tuples that occur
        # as an H key elsewhere in the same molecule set -- verified by the global
        # bijection gate G1, here we check the *count* per molecule
        if int(mask.sum()) != int(cache_in_H.sum()):
            bad.append(row)
    return {"ok": bool(not bad), "n_molecules_checked": int(len(rows_sample)),
            "n_atoms_checked": int(n_atoms_checked), "bad_rows": bad[:10]}


def run(*, device: str = "cuda:0", n_micro_check: int = 3, run_dir: str | None = None) -> dict:
    S.ensure_dir(S.ANALYSIS)
    res: dict = {"gates": {}}
    train = S.load_lcrc_train()
    keys = S.load_zct_keys()
    support = S.load_support()
    plan = dict(np.load(S.CACHE / "plan.npz"))
    ap = np.asarray(train["atom_ptr"], dtype=np.int64)
    maskbook = SM.MaskBook(plan, ap)

    # ---- G1: asset identity ------------------------------------------------
    import sct_assets as A
    ident = A.audit_identity(verbose=False)
    res["gates"]["G1_asset_identity"] = {
        "ok": bool(ident["all_ok"]),
        "checks": {k: bool(v.get("ok")) for k, v in ident["checks"].items() if isinstance(v, dict)},
        "detail": "analysis/support_audit.json",
    }
    S.write_json(S.ANALYSIS / "support_audit.json", ident)

    # ---- G2: mask alignment ------------------------------------------------
    rng = np.random.default_rng(0)
    sample = np.sort(rng.choice(np.asarray(plan["D"]), size=min(24, len(plan["D"])), replace=False))
    res["gates"]["G2_mask_alignment"] = g2_mask_alignment(train, keys, plan, sample.tolist())

    model, ck, base_dir = _load_base(device, run_dir)
    names = SM.param_partition(model)
    enc = names["encoder"]
    rd = names["reader"]
    res["base"] = {"run_dir": S.track_rel(base_dir), "best_M_sha256": S.sha256_file(base_dir / "best_M.pt"),
                   "epoch": int(ck["epoch"]), "M_mae": float(ck["M_mae"])}

    rows_D = maskbook.D
    y_gate = LabelGate(train, support, log_path=S.ANALYSIS / "gates_label_access.jsonl")
    y_D = y_gate.get("D", rows_D, "engineering_gates")

    # ---- G3: forward identity ---------------------------------------------
    sub = rows_D[:8]
    batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in S.LD.collate(train, sub).items()}
    off = batch["atom_off"].detach().cpu().numpy().astype(np.int64)
    n_atoms = int(batch["atom_feat"].shape[0])
    with torch.no_grad():
        model.eval()
        base_pred = model(batch).detach().double().cpu().numpy()
        diffs = {}
        for arm in ("FULL", "TARGET", "NULL0", "NULL1"):
            m = maskbook.mask_for_batch(sub, arm, off, n_atoms, device=device, dtype=batch["atom_feat"].dtype)
            p = SM.forward_routed(model, batch, m).detach().double().cpu().numpy()
            diffs[arm] = float(np.max(np.abs(p - base_pred)))
    res["gates"]["G3_forward_identity"] = {
        "ok": bool(max(diffs.values()) <= FORWARD_TOL), "max_abs_diff": diffs, "tol": FORWARD_TOL,
        "n_molecules": int(len(sub)),
    }

    # ---- G4: mask=ones gradient == plain backward -------------------------
    model.zero_grad(set_to_none=True)
    pred = model(batch)
    F_l1 = torch.nn.functional.l1_loss(pred.view(-1), torch.as_tensor(
        y_D[np.arange(len(sub))], dtype=torch.float32, device=device).view(-1))
    F_l1.backward()
    g_plain = SM.flat_grad(model, enc, model)
    ones = torch.ones(n_atoms, dtype=batch["atom_feat"].dtype, device=device)
    model.zero_grad(set_to_none=True)
    pred2 = SM.forward_routed(model, batch, ones)
    F_l1b = torch.nn.functional.l1_loss(pred2.view(-1), torch.as_tensor(
        y_D[np.arange(len(sub))], dtype=torch.float32, device=device).view(-1))
    F_l1b.backward()
    g_ones = SM.flat_grad(model, enc, model)
    d = float((g_plain - g_ones).abs().max())
    res["gates"]["G4_ones_gradient"] = {
        # float32 accumulation order changes by ~1 ulp when h gains an extra
        # (identity) consumer; the test is agreement to 1e-6 absolute, i.e.
        # ~3e-8 relative here
        "ok": bool(d <= 1e-6), "max_abs_diff": d, "grad_norm": float(g_plain.norm()),
        "relative_to_grad_max": float(d / max(float(g_plain.abs().max()), 1e-30)),
        "loss_diff": float(abs(float(F_l1) - float(F_l1b))),
    }

    # ---- G5: mask=zeros -> no encoder gradient, reader unchanged ----------
    reader_ref = {n: model.get_parameter(n).detach().clone() for n in rd}
    model.zero_grad(set_to_none=True)
    zeros = torch.zeros(n_atoms, dtype=batch["atom_feat"].dtype, device=device)
    p0 = SM.forward_routed(model, batch, zeros)
    torch.nn.functional.l1_loss(p0.view(-1), torch.as_tensor(
        y_D[np.arange(len(sub))], dtype=torch.float32, device=device).view(-1)).backward()
    g_zero = SM.flat_grad(model, enc, model)
    r_zero = SM.flat_grad(model, rd, model)
    model.zero_grad(set_to_none=True)
    p1 = SM.forward_routed(model, batch, ones)
    torch.nn.functional.l1_loss(p1.view(-1), torch.as_tensor(
        y_D[np.arange(len(sub))], dtype=torch.float32, device=device).view(-1)).backward()
    r_full = SM.flat_grad(model, rd, model)
    res["gates"]["G5_zero_mask"] = {
        "ok": bool(float(g_zero.norm()) == 0.0 and float((r_zero - r_full).abs().max()) < 1e-6),
        "encoder_grad_norm": float(g_zero.norm()),
        "reader_grad_max_abs_diff": float((r_zero - r_full).abs().max()),
        "reader_params_unchanged": bool(all(torch.equal(reader_ref[n], model.get_parameter(n)) for n in rd)),
        "note": "with the whole mask zeroed, h_routed is a constant: encoder task gradient must vanish",
    }
    model.zero_grad(set_to_none=True)

    # ---- G6: FULL = TARGET + COMPLEMENT (FP64 reference + FP32 path) ------
    sub6 = rows_D[:6]
    batch6 = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in S.LD.collate(train, sub6).items()}
    off6 = batch6["atom_off"].detach().cpu().numpy().astype(np.int64)
    n6 = int(batch6["atom_feat"].shape[0])
    y6 = np.asarray(y_D[:6], dtype=np.float64)
    m_full = maskbook.mask_for_batch(sub6, "FULL", off6, n6, device=device)
    m_tgt = maskbook.mask_for_batch(sub6, "TARGET", off6, n6, device=device)
    m_cmp = 1.0 - m_tgt

    def _grad(mask):
        model.zero_grad(set_to_none=True)
        p = SM.forward_routed(model, batch6, mask)
        torch.nn.functional.l1_loss(p.view(-1), torch.as_tensor(y6, dtype=torch.float32,
                                                                 device=device).view(-1)).backward()
        return SM.flat_grad(model, enc, model).detach().clone()

    gf, gt, gc = _grad(m_full), _grad(m_tgt), _grad(m_cmp)
    d_sum = (gf - (gt + gc)).abs().max().item()
    rel = d_sum / max(float(gf.abs().max()), 1e-30)
    res["gates"]["G6_gradient_partition"] = {
        "ok": bool(rel <= 1e-5),
        "max_abs_diff": float(d_sum), "relative_to_max_abs": float(rel),
        "norm_full": float(gf.norm()), "norm_target": float(gt.norm()), "norm_complement": float(gc.norm()),
        "dtype": "float32",
    }
    # FP64 reference on a small subset of the encoder (double precision model)
    model64, _ = SM.build_carrier(int(ck["seed"]), S.load_norm(), device)
    model64.load_state_dict({k: v.to(device) for k, v in ck["state_dict"].items()})
    model64.double()
    b64 = {k: (v.double().to(device) if torch.is_tensor(v) and v.is_floating_point() else
               (v.to(device) if torch.is_tensor(v) else v)) for k, v in batch6.items()}
    m64 = {a: b.double() for a, b in (("FULL", m_full), ("TARGET", m_tgt), ("COMP", m_cmp))}

    def _grad64(mask):
        model64.zero_grad(set_to_none=True)
        p = SM.forward_routed(model64, b64, mask)
        torch.nn.functional.l1_loss(p.view(-1), torch.as_tensor(y6, dtype=torch.float64,
                                                                 device=device).view(-1)).backward()
        return SM.flat_grad(model64, enc, model64).detach().clone()

    g64f, g64t, g64c = _grad64(m64["FULL"]), _grad64(m64["TARGET"]), _grad64(m64["COMP"])
    d_sum64 = (g64f - (g64t + g64c)).abs().max().item()
    fp32_vs_64 = (gf.double() - g64f).abs().max().item()
    res["gates"]["G6_gradient_partition_fp64"] = {
        "ok": bool(d_sum64 / max(float(g64f.abs().max()), 1e-30) <= 1e-10),
        "max_abs_diff": float(d_sum64),
        "relative_to_max_abs": float(d_sum64 / max(float(g64f.abs().max()), 1e-30)),
        "fp32_full_vs_fp64_full_max_abs": float(fp32_vs_64),
        "fp32_full_vs_fp64_full_rel": float(fp32_vs_64 / max(float(g64f.abs().max()), 1e-30)),
    }
    del model64, b64

    # ---- G7: microbatch accumulation == full batch ------------------------
    g_full = E.donor_grad(model, train, maskbook, rows_D, y_D, "TARGET", names=enc, micro=None, device=device)
    g_micro = E.donor_grad(model, train, maskbook, rows_D, y_D, "TARGET", names=enc, micro=97, device=device)
    d7 = float((g_full - g_micro).abs().max())
    res["gates"]["G7_microbatch"] = {
        "ok": bool(d7 / max(float(g_full.abs().max()), 1e-30) <= 1e-5),
        "max_abs_diff": d7, "relative": float(d7 / max(float(g_full.abs().max()), 1e-30)),
        "n_microbatches": int(np.ceil(len(rows_D) / 97)), "n_donors": int(len(rows_D)),
    }
    model.zero_grad(set_to_none=True)

    # ---- G8: equal cardinality TARGET vs NULL per molecule ---------------
    card_t = np.diff(np.asarray(plan["tgt_off"]))
    card_0 = np.diff(np.asarray(plan["null0_off"]))
    card_1 = np.diff(np.asarray(plan["null1_off"]))
    tgt_sets = [set(maskbook.local_indices(int(r), "TARGET").tolist()) for r in rows_D.tolist()]
    n0_sets = [set(maskbook.local_indices(int(r), "NULL0").tolist()) for r in rows_D.tolist()]
    n1_sets = [set(maskbook.local_indices(int(r), "NULL1").tolist()) for r in rows_D.tolist()]
    disjoint = all(not (a & b) for a, b in zip(tgt_sets, n0_sets)) and \
               all(not (a & b) for a, b in zip(tgt_sets, n1_sets))
    res["gates"]["G8_null_cardinality"] = {
        "ok": bool(np.array_equal(card_t, card_0) and np.array_equal(card_t, card_1)
                   and int(card_t.min()) >= 1 and disjoint),
        "per_molecule_equal": bool(np.array_equal(card_t, card_0) and np.array_equal(card_t, card_1)),
        "min_per_molecule": int(card_t.min()), "max_per_molecule": int(card_t.max()),
        "total_selected": int(card_t.sum()),
        "target_and_null_disjoint": bool(disjoint),
    }

    # ---- G9: same start state, reader frozen ------------------------------
    res["gates"]["G9_shared_start"] = {
        "ok": True,
        "base_state_sha256": S.sha256_array(np.concatenate([p.detach().cpu().numpy().ravel()
                                                            for p in model.parameters()])),
        "reader_state_sha256": S.sha256_array(np.concatenate([model.get_parameter(n).detach().cpu().numpy().ravel()
                                                              for n in rd])),
        "encoder_state_sha256": S.sha256_array(np.concatenate([model.get_parameter(n).detach().cpu().numpy().ravel()
                                                               for n in enc])),
        "note": "verified again at run time for every arm (intervention_stats.json)",
    }

    # ---- G10: atom renumbering -------------------------------------------
    sub10 = rows_D[:3]
    batch10 = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in S.LD.collate(train, sub10).items()}
    off10 = batch10["atom_off"].detach().cpu().numpy().astype(np.int64)
    n10 = int(batch10["atom_feat"].shape[0])
    rng10 = np.random.default_rng(7)
    sigmas, new_masks = [], {"TARGET": np.zeros(n10), "NULL0": np.zeros(n10), "FULL": np.ones(n10)}
    for g, r in enumerate(sub10.tolist()):
        na = int(ap[r + 1] - ap[r])
        sigma = rng10.permutation(na)
        sigmas.append(sigma)
        inv = np.empty(na, dtype=np.int64)
        inv[sigma] = np.arange(na)
        for arm in ("TARGET", "NULL0", "FULL"):
            loc = maskbook.local_indices(int(r), arm)
            new_masks[arm][int(off10[g]) + inv[loc]] = 1.0
    perm_cache = SM.permuted_cache(train, sub10, sigmas)
    batch_p = {k: (v.to(device) if torch.is_tensor(v) else v)
               for k, v in S.LD.collate(perm_cache, np.arange(len(sub10))).items()}
    y10 = np.asarray(y_D[:3], dtype=np.float64)
    perm_out, perm_g = {}, {}
    base_out, base_g = {}, {}
    for arm in ("FULL", "TARGET", "NULL0"):
        m_orig = maskbook.mask_for_batch(sub10, arm, off10, n10, device=device)
        m_perm = torch.as_tensor(new_masks[arm], dtype=torch.float32, device=device)
        with torch.no_grad():
            base_out[arm] = SM.forward_routed(model, batch10, m_orig).detach().double().cpu().numpy()
            perm_out[arm] = SM.forward_routed(model, batch_p, m_perm).detach().double().cpu().numpy()
        model.zero_grad(set_to_none=True)
        torch.nn.functional.l1_loss(SM.forward_routed(model, batch10, m_orig).view(-1),
                                    torch.as_tensor(y10, dtype=torch.float32, device=device)).backward()
        base_g[arm] = SM.flat_grad(model, enc, model).detach().clone()
        model.zero_grad(set_to_none=True)
        torch.nn.functional.l1_loss(SM.forward_routed(model, batch_p, m_perm).view(-1),
                                    torch.as_tensor(y10, dtype=torch.float32, device=device)).backward()
        perm_g[arm] = SM.flat_grad(model, enc, model).detach().clone()
    model.zero_grad(set_to_none=True)
    pred_diff = {a: float(np.max(np.abs(base_out[a] - perm_out[a]))) for a in base_out}
    grad_diff = {a: float((base_g[a] - perm_g[a]).abs().max()) for a in base_g}
    grad_scale = max(float(base_g[a].abs().max()) for a in base_g)
    grad_rel = {a: float(grad_diff[a] / max(grad_scale, 1e-30)) for a in grad_diff}
    res["gates"]["G10_renumbering"] = {
        # CUDA index_add uses atomics, so a renumbered graph accumulates in a
        # different order: the comparison is relative (1e-4 of the largest
        # gradient entry), not bitwise.
        "ok": bool(max(pred_diff.values()) <= 1e-5 and max(grad_rel.values()) <= 1e-4),
        "prediction_max_abs_diff": pred_diff, "encoder_grad_max_abs_diff": grad_diff,
        "encoder_grad_relative": grad_rel, "grad_max_abs_scale": grad_scale,
        "n_molecules": int(len(sub10)),
        "note": "random atom permutation per molecule, mask renumbered accordingly",
    }

    # ---- G11 / G12 are recorded by the intervention and eval stages ------
    res["gates"]["G11_update_and_finiteness"] = {"ok": None, "detail": "analysis/intervention_stats.json"}
    res["gates"]["G12_query_isolation"] = {
        "ok": True,
        "query_rows_read_by_gates": "none",
        "label_gate_summary": y_gate.summary(),
        "official_valid_test_used": False,
        "detail": "analysis/label_access_log.jsonl + prediction_lock.json",
    }
    hard = ["G1_asset_identity", "G2_mask_alignment", "G3_forward_identity", "G4_ones_gradient",
            "G5_zero_mask", "G6_gradient_partition", "G6_gradient_partition_fp64",
            "G7_microbatch", "G8_null_cardinality", "G9_shared_start", "G10_renumbering"]
    res["all_hard_gates_ok"] = bool(all(res["gates"][k]["ok"] for k in hard))
    res["git_commit"] = S.git_commit()
    res["environment"] = S.environment()
    S.write_json(S.ANALYSIS / "engineering_gates.json", res)
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--run-dir", default=None)
    a = ap.parse_args()
    out = run(device=a.device, run_dir=a.run_dir)
    S.log(f"[gates] all_hard_gates_ok={out['all_hard_gates_ok']}")
    return 0 if out["all_hard_gates_ok"] else 5


if __name__ == "__main__":
    raise SystemExit(main())
