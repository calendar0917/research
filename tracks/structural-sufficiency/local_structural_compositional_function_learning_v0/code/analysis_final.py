"""Final contrasts, signature support, function trace, cases and branch decisions."""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

import lscf_common as L
import lscf_model as M
import lscf_structure as S
import lscf_train as T
import spba_common as C
import msds_enum as E

ARMS = [
    ("P-COUNT", "reference"), ("P-GINE2", "reference"), ("P-GINE5", "reference"),
    ("P-R2", "reference"),
    ("A-LINEAR", "A"), ("A-POST", "A"), ("A-LOCAL", "A"),
    ("A-GINE2-POST", "A"), ("A-GINE2-LOCAL", "A"),
    ("B-POST", "B"), ("B-LOCAL", "B"),
    ("B-R2-POST", "B"), ("B-R2-LOCAL", "B"),
    ("C1-MOTIF-LOCAL", "C"), ("C2-MOTIF-EARLY", "C"), ("C3-PRIMITIVE-LOCAL", "C"),
    ("K4-LOCAL", "D"), ("K4-EARLY", "D"),
]


def pred_of(tag: str) -> tuple[np.ndarray, np.ndarray] | None:
    if tag.startswith("P-"):
        p = L.SPBA / "runs" / tag / "predictions.npz"
        if not p.is_file():
            return None
        z = np.load(p)
        return np.asarray(z["row_id"], np.int64), np.asarray(z["pred_best"], np.float64)
    p = L.RUNS / tag / "predictions.npz"
    if not p.is_file():
        return None
    z = np.load(p)
    return np.asarray(z["row_id"], np.int64), np.asarray(z["pred_best"], np.float64)


def report_of(tag: str) -> dict:
    p = (L.SPBA / "runs" / tag / "report.json") if tag.startswith("P-") else (
        L.RUNS / tag / "report.json")
    return L.read_json(p) if p.is_file() else {}


def metrics_rows() -> list[dict]:
    rows = []
    allowed = L.allowed_rows()
    y = L.labels()
    pos = {int(r): i for i, r in enumerate(allowed.tolist())}
    for tag, group in ARMS:
        got = pred_of(tag)
        if got is None:
            continue
        rid, pred = got
        if not np.array_equal(rid, allowed):
            raise ValueError(f"{tag} row order drift")
        rep = report_of(tag)
        row = {"arm": tag, "group": group}
        for s in ("fit", "check", "train", "valid"):
            idx = L.rows()[s]
            ii = np.asarray([pos[int(r)] for r in idx.tolist()], np.int64)
            m = C.point_metrics(y[idx], pred[ii])
            row[f"{s}_rmse"] = m["rmse"]
            row[f"{s}_mae"] = m["mae"]
            row[f"{s}_spearman"] = m["spearman"]
        row["best_epoch"] = rep.get("best_epoch", 0)
        row["parameters"] = rep.get("total_parameters", rep.get("active_parameters", 0))
        row["seconds"] = rep.get("seconds", 0.0)
        row["gpu_hours"] = rep.get("gpu_hours", 0.0)
        row["source"] = ("SPBA-v0 frozen" if tag.startswith("P-") else "LSCF-v0")
        rows.append(row)
    L.write_csv(L.ANALYSIS / "main_metrics.csv", rows)
    return rows


def boot(scaf_sub):
    codes, inv = np.unique(scaf_sub, return_inverse=True)
    rng = np.random.default_rng(L.SEED)
    W = rng.multinomial(scaf_sub.size, np.full(codes.size, 1.0 / codes.size),
                        size=1000).astype(np.float64)
    return inv, int(codes.size), W


def contrasts() -> dict:
    allowed = L.allowed_rows()
    pos = {int(r): i for i, r in enumerate(allowed.tolist())}
    y = L.labels()
    scaf = L.scaffolds()[allowed]
    defs = [
        ("A-POST", "A-LOCAL"),
        ("P-GINE2", "A-GINE2-LOCAL"),
        ("A-GINE2-POST", "A-GINE2-LOCAL"),
        ("B-POST", "B-LOCAL"),
        ("B-R2-POST", "B-R2-LOCAL"),
        ("C2-MOTIF-EARLY", "C1-MOTIF-LOCAL"),
        ("C3-PRIMITIVE-LOCAL", "C1-MOTIF-LOCAL"),
        ("P-COUNT", "C1-MOTIF-LOCAL"),
        ("B-LOCAL", "C1-MOTIF-LOCAL"),
        ("P-GINE2", "C1-MOTIF-LOCAL"),
        ("C1-MOTIF-LOCAL", "K4-LOCAL"),
        ("C2-MOTIF-EARLY", "K4-EARLY"),
    ]
    out = {}
    for base, cand in defs:
        gb, gc = pred_of(base), pred_of(cand)
        if gb is None or gc is None:
            continue
        pb, pc = gb[1], gc[1]
        rec = {}
        for s in ("check", "valid"):
            ii = np.asarray([pos[int(r)] for r in L.rows()[s].tolist()], np.int64)
            inv, k, W = boot(scaf[ii])
            rec[s] = C.paired_scaffold_bootstrap(y[L.rows()[s]], pb[ii], pc[ii],
                                                 inv, k, W)
        out[f"{cand}_vs_{base}"] = rec
    L.write_json(L.ANALYSIS / "paired_contrasts.json", out)
    return out


# ---------------------------------------------------------------------------
# function trace / frozen removal
# ---------------------------------------------------------------------------


def load_c1(inv, device="cpu"):
    tag = "C1-MOTIF-LOCAL"
    p = L.RUNS / tag / "best.pt"
    if not p.is_file():
        return None, None
    blob = torch.load(p, map_location="cpu", weights_only=False)
    model = M.CompositionModel("local", (1, 2, 3, 4))
    model.load_state_dict(blob["state_dict"])
    model.eval()
    return model, blob


def function_trace(inv) -> dict:
    model, blob = load_c1(inv)
    if model is None:
        return {"status": "checkpoint missing"}
    device = "cpu"
    U = torch.from_numpy(np.ascontiguousarray(inv["desc"]))
    batcher = T.CompositionBatcher(inv, device)
    n_atoms = int(inv["n_atoms"])
    q = np.zeros(n_atoms)
    z = np.zeros((n_atoms, 132))
    with torch.no_grad():
        for s in range(0, inv["n_mol"], 128):
            rows = np.arange(s, min(s + 128, int(inv["n_mol"])))
            b = batcher.batch(rows)
            zz, qq, _ = model.per_atom(b, U)
            a0, a1 = int(inv["mol_atom_ptr"][rows[0]]), int(inv["mol_atom_ptr"][rows[-1] + 1])
            q[a0:a1] = qq.numpy()
            z[a0:a1] = zz.numpy()
    mu, sd = L.target_scaler()
    sig, entries = S.root_signatures(inv)
    within = []
    for sid in np.unique(sig).tolist():
        idx = np.nonzero(sig == sid)[0]
        if idx.size > 1:
            within.append(float(np.abs(q[idx] - q[idx[0]]).max()))
    # decomposition check
    mol_pred = np.zeros(int(inv["n_mol"]))
    max_dec = 0.0
    with torch.no_grad():
        for s in range(0, inv["n_mol"], 128):
            rows = np.arange(s, min(s + 128, int(inv["n_mol"])))
            b = batcher.batch(rows)
            p = model(b, U)
            a0, a1 = int(inv["mol_atom_ptr"][rows[0]]), int(inv["mol_atom_ptr"][rows[-1] + 1])
            n = np.diff(inv["mol_atom_ptr"])[rows]
            # exact per-molecule mean of q
            qsum = np.add.reduceat(q[a0:a1], np.concatenate([[0], np.cumsum(n)[:-1]]))
            manual = float(model.bias) + qsum / n
            max_dec = max(max_dec, float(np.abs(manual - p.numpy()).max()))
            mol_pred[s:s + rows.size] = p.numpy()
    # frozen removal: zero the size3/4 blocks for the same model
    model_prim = M.CompositionModel("local", (1, 2))
    model_prim.load_state_dict(model.state_dict(), strict=False)
    model_prim.eval()
    arm_prim = T.CompositionArm(model_prim, inv, "cpu", "FROZEN-REMOVAL")
    pred_rm = arm_prim.predict(np.arange(int(inv["n_mol"]))) * sd + mu
    full = mol_pred * sd + mu
    idx = T.indices_of(inv["allowed_rows"])
    y = L.labels()
    out = {
        "checkpoint": L.rel(L.RUNS / "C1-MOTIF-LOCAL" / "best.pt"),
        "checkpoint_sha256": L.sha256_file(L.RUNS / "C1-MOTIF-LOCAL" / "best.pt"),
        "n_signatures": int(len(entries)),
        "n_signatures_repeated": int(len(within)),
        "max_within_signature_q_abs_dev": float(max(within)) if within else 0.0,
        "local_decomposition_max_abs_err_std_units": float(max_dec),
        "prediction_raw_mean": float(full.mean()),
        "contribution_abs_mean_raw_units": float(np.mean(np.abs(sd * q / np.repeat(
            np.diff(inv["mol_atom_ptr"]), np.diff(inv["mol_atom_ptr"]))))),
        "frozen_removal": {
            "check_rmse": C.rmse(y[L.rows()["check"]], pred_rm[idx["check"]]),
            "valid_rmse": C.rmse(y[L.rows()["valid"]], pred_rm[idx["valid"]]),
            "prediction_mean_abs_shift": float(np.mean(np.abs(pred_rm - full))),
            "note": ("frozen-model removal of size-3/4 objects; distribution shift, "
                     "not a causal chemical effect")},
        "primitive_retrained": (report_of("C3-PRIMITIVE-LOCAL").get("metrics_best", {})
                                .get("check", {})),
        "per_root_contribution": {
            "unit": "sigma_y * q_v / N_G (original label units)",
            "definition": "prediction = mu + sigma*b + sum_v contribution_v",
        },
    }
    L.write_json(L.ANALYSIS / "function_trace_audit.json", out)
    return out


# ---------------------------------------------------------------------------
# cases
# ---------------------------------------------------------------------------


def cert_text(cert: tuple) -> str:
    k, atoms, bits, battrs = cert
    labs = [E.atom_label(a, "FULL") for a in atoms]
    ed = []
    for p, (i, j) in enumerate(L.PAIRS):
        if i < k and j < k and bits[p]:
            ed.append(f"{labs[i]}-{labs[j]}:{E.bond_label(battrs[p], 'FULL')}")
    return f"k{k}[" + " ".join(labs) + "](" + ",".join(ed) + ")"


def cases(inv) -> str:
    model, blob = load_c1(inv)
    sd, mu = L.target_scaler()
    certs = [eval(x) if isinstance(x, str) else tuple(x) for x in inv["desc_certs"]]
    sig, entries = S.root_signatures(inv)
    y = L.labels()
    rows = L.rows()
    pos = {int(r): i for i, r in enumerate(inv["allowed_rows"].tolist())}
    # predictions for case 3
    p1 = pred_of("C1-MOTIF-LOCAL")
    p2 = pred_of("C2-MOTIF-EARLY")
    out = ["# Structural cases (LSCF-v0)", ""]
    if model is None:
        return "# Structural cases\n\nC1 checkpoint missing; train a model first.\n"
    # ---- case 1: same motif type in different local compositions
    tids = np.asarray(inv["type_id"])
    counts = np.asarray(inv["type_count_n"])
    ttypes = np.asarray(inv["type_count_type"])
    motif_types = [(int(t), float(counts[ttypes == t].sum())) for t in tids.tolist()
                   if t >= 1_000_000]
    motif_types.sort(key=lambda x: -x[1])
    chosen = None
    for tid, mass in motif_types[:20]:
        # find rooted entries of this type and their signatures
        js = np.nonzero(inv["ent_type"] == tid)[0]
        atoms = np.searchsorted(inv["root_ptr"], js, side="right") - 1
        sigs = sig[atoms]
        if np.unique(sigs).size < 2:
            continue
        seen = {}
        for a, s_id in zip(atoms.tolist(), sigs.tolist()):
            mol = int(inv["atom_mol"][int(a)])
            seen.setdefault(int(s_id), (int(a), mol))
        picks = list(seen.items())
        pair = None
        for i in range(len(picks)):
            for j in range(i + 1, len(picks)):
                if picks[i][1][1] != picks[j][1][1]:
                    pair = [picks[i], picks[j]]
                    break
            if pair:
                break
        if pair:
            chosen = (tid, pair)
            break
    if chosen:
        tid, pairs = chosen
        out += ["## Case 1 — same basic structure, different local composition", ""]
        out.append(f"Motif type `{tid}` (frozen FULL size-3/4, D_fit support mass "
                   f"{dict(motif_types).get(tid, 0):.0f}).")
        for sid, (a, mol) in pairs:
            m = int(mol)
            out.append(f"- root in molecule {int(inv['allowed_rows'][m])}: "
                       f"signature `{sid}` with {len(entries[sid])} rooted objects; "
                       f"orders {dict(Counter(int(o) for o, _, _ in entries[sid]))}")
        out.append("")
    # ---- case 2: unseen full local composition from seen types
    sig_support = L.read_json(L.ANALYSIS / "local_signature_support.json")
    unseen = sig_support["per_split"]["check"]["unseen_local_composition_root_mass"]
    out += ["## Case 2 — unseen complete local composition", "",
            f"Check-split root mass with a signature not present in D_fit: {unseen:.4f}. "
            "Every individual motif type in these signatures is in the frozen vocabulary "
            "(it was discovered from D_fit), so this is compositional novelty only.", ""]
    # pick a check molecule with a high unseen root mass
    fit_atoms = np.isin(inv["atom_mol"],
                        [pos[int(r)] for r in rows["fit"].tolist()])
    seen_sig = set(sig[fit_atoms].tolist())
    best = (-1, None)
    for m, r in enumerate(inv["allowed_rows"].tolist()):
        if int(r) not in set(rows["check"].tolist()):
            continue
        a0, a1 = int(inv["mol_atom_ptr"][m]), int(inv["mol_atom_ptr"][m + 1])
        frac = np.mean([int(x) not in seen_sig for x in sig[a0:a1].tolist()])
        if frac > best[0]:
            best = (frac, m)
    if best[1] is not None:
        m = best[1]
        a0, a1 = int(inv["mol_atom_ptr"][m]), int(inv["mol_atom_ptr"][m + 1])
        uns = [a for a in range(a0, a1) if int(sig[a]) not in seen_sig][:2]
        out.append(f"Example molecule row {int(inv['allowed_rows'][m])}: root unseen "
                   f"fraction {best[0]:.3f}.")
        for a in uns:
            comp = Counter()
            for j in range(int(inv["root_ptr"][a]), int(inv["root_ptr"][a + 1])):
                comp[int(inv["ent_order"][j])] += 1
            out.append(f"- root order composition {dict(comp)}; "
                       f"all component descriptors are D_fit-seen, the exact multiset is not.")
        out.append("")
    # ---- case 3: LOCAL vs EARLY computation
    if p1 is not None and p2 is not None:
        rid = p1[0]
        assert np.array_equal(rid, p2[0])
        diff = np.abs(p1[1] - p2[1])
        k = int(np.argmax(diff))
        r = int(rid[k])
        m = pos.get(r)
        if m is not None:
            a0, a1 = int(inv["mol_atom_ptr"][m]), int(inv["mol_atom_ptr"][m + 1])
            out += ["## Case 3 — what LOCAL and EARLY compute differently", "",
                    f"Row {r}: C1 LOCAL = {p1[1][k]:.4f}, C2 EARLY = {p2[1][k]:.4f}, "
                    f"difference {diff[k]:.4f}; label {y[r]:.4f}.",
                    f"The molecule has {a1-a0} roots; the local response is computed "
                    "per root before averaging, while EARLY applies the same function "
                    "to the pooled 132-d composition.", ""]
    # ---- case 4: full prediction decomposition
    if p1 is not None:
        rid = p1[0]
        m = pos.get(int(rid[0]))
        if m is not None:
            a0, a1 = int(inv["mol_atom_ptr"][m]), int(inv["mol_atom_ptr"][m + 1])
            n = a1 - a0
            zs = np.zeros((n, 132))
            U = torch.from_numpy(np.ascontiguousarray(inv["desc"]))
            batcher = T.CompositionBatcher(inv, "cpu")
            b = batcher.batch(np.asarray([m]))
            with torch.no_grad():
                zz, qq, _ = model.per_atom(b, U)
            q = qq.numpy()
            contrib = sd * q / n
            order = np.argsort(-np.abs(contrib))[:4]
            out += ["## Case 4 — exact local contribution trace", "",
                    f"Row {int(rid[0])}: prediction = mu + sigma*b + sum_v contribution_v.",
                    f"mu={mu:.4f}, sigma*b={sd*float(model.bias):.4f}, "
                    f"sum contributions={contrib.sum():.4f}, "
                    f"prediction={mu + sd*float(model.bias) + contrib.sum():.4f}.",
                    "", "| root | z order counts | contribution | top rooted content |",
                    "|---|---|---:|---|"]
            for a in order.tolist():
                comp = Counter()
                certs_at = []
                for j in range(int(inv["root_ptr"][a0 + a]), int(inv["root_ptr"][a0 + a + 1])):
                    comp[int(inv["ent_order"][j])] += 1
                    certs_at.append(cert_text(certs[int(inv["ent_desc"][j])]))
                out.append(f"| {a} | {dict(comp)} | {contrib[a]:+.4f} | "
                           f"{'; '.join(certs_at[:2])} |")
            out.append("")
    out.append("These cases are computational traces. A scalar response is not assigned "
               "a chemical interpretation.")
    text = "\n".join(out) + "\n"
    (L.ANALYSIS / "structural_cases.md").write_text(text)
    return text


# ---------------------------------------------------------------------------
# branch decisions
# ---------------------------------------------------------------------------


def decision() -> dict:
    def m(tag, split="check"):
        r = report_of(tag)
        return r.get("metrics_best", {}).get(split, {}).get("rmse", float("nan"))

    def mv(tag):
        return m(tag, "valid")

    out = {"layer_I": {}, "layer_II": {}, "layer_III": {}, "gates": {}}
    pg = m("P-GINE2")
    a_local = m("A-LOCAL")
    ag_local = m("A-GINE2-LOCAL")
    a_post = m("A-POST")
    ag_post = m("A-GINE2-POST")
    signal = ((a_local - pg) <= 0.03 or (ag_local - pg) <= 0.03)
    valid_ok = (mv("A-LOCAL") - mv("P-GINE2") <= 0.03 and
                mv("A-GINE2-LOCAL") - mv("P-GINE2") <= 0.03)
    out["layer_I"] = {
        "A-LOCAL_check": a_local, "A-POST_check": a_post,
        "A-GINE2-LOCAL_check": ag_local, "A-GINE2-POST_check": ag_post,
        "P-GINE2_check": pg,
        "local_within_0.03": bool(signal),
        "valid_not_clearly_worse": bool(valid_ok),
        "label": ("LOCAL_SCALAR_EXPRESSIBILITY_SIGNAL" if signal and valid_ok
                  else ("GLOBAL_NONLINEAR_COMBINATION_NEEDED"
                        if (a_post < a_local - 0.01 or ag_post < ag_local - 0.01)
                        else "FUNCTIONAL_FORM_UNRESOLVED")),
    }
    b_local, b_post = m("B-LOCAL"), m("B-POST")
    br_local, br_post = m("B-R2-LOCAL"), m("B-R2-POST")
    out["layer_II"] = {
        "B-LOCAL_check": b_local, "B-POST_check": b_post,
        "B-R2-LOCAL_check": br_local, "B-R2-POST_check": br_post,
        "P-R2_reference_check": m("P-R2"),
        "label": ("NON_MP_LOCAL_FUNCTION_SUPPORTED"
                  if (br_local <= br_post + 0.05 and br_local < 0.85)
                  else ("NON_MP_ENCODER_LIMITED" if br_local > br_post + 0.05
                        else "NON_MP_RESULT_INCONCLUSIVE")),
    }
    c1, c2, c3 = m("C1-MOTIF-LOCAL"), m("C2-MOTIF-EARLY"), m("C3-PRIMITIVE-LOCAL")
    g_motif = c3 - c1
    g_comp = c2 - c1
    comp_valid_ok = (mv("C1-MOTIF-LOCAL") - mv("C2-MOTIF-EARLY")) <= 0.03
    perf = c1 <= m("P-COUNT") + 0.05
    local_forms_weak = (a_local > a_post + 0.03
                        and ag_local > ag_post + 0.03
                        and br_local > br_post + 0.03)
    if g_motif >= 0.02 and g_comp >= 0.02 and comp_valid_ok and perf:
        label = "DISCOVERED_STRUCTURE_COMPOSITION_PROMISING"
    elif g_motif > 0 and g_comp <= 0:
        label = "STRUCTURE_CONTENT_SIGNAL_ONLY"
    elif g_comp > 0:
        label = "LOCAL_COMPOSITION_MECHANISM_ONLY"
    elif local_forms_weak:
        label = "SCALAR_LOCAL_FORM_UNSUPPORTED"
    elif out["layer_I"]["label"] == "LOCAL_SCALAR_EXPRESSIBILITY_SIGNAL":
        label = "REFERENCE_COMPUTATION_SUPPORTED_STRUCTURE_BRIDGE_FAILED"
    else:
        label = "STRUCTURE_CONTENT_SIGNAL_ONLY"
    out["layer_III"] = {
        "C1_check": c1, "C2_check": c2, "C3_check": c3,
        "P-COUNT_check": m("P-COUNT"), "B-R2-LOCAL_check": br_local,
        "P-GINE2_check": pg,
        "gate_motif_gain_check": g_motif, "gate_composition_gain_check": g_comp,
        "gate_motif_pass": bool(g_motif >= 0.02 and
                                (mv("C1-MOTIF-LOCAL") - mv("C3-PRIMITIVE-LOCAL")) <= 0.03),
        "gate_composition_pass": bool(g_comp >= 0.02 and comp_valid_ok),
        "gate_performance_pass": bool(perf),
        "local_scalar_forms_weak": bool(local_forms_weak),
        "pre_registered_thresholds_met": bool(g_motif >= 0.02 or g_comp >= 0.02),
        "label": label,
    }
    k4 = report_of("K4-LOCAL")
    out["phase_D"] = {
        "triggered": bool(k4),
        "K4_check": m("K4-LOCAL"),
        "scalar_check": c1,
        "label": ("LOW_DIMENSIONAL_RESPONSE_SIGNAL" if k4 and m("K4-LOCAL") < c1 - 0.02
                  else "K4_NOT_TRIGGERED" if not k4 else "K4_NO_GAIN"),
    }
    out["phase_E_ensemble"] = {"executed": False,
                               "reason": "not triggered within the GPU/wall budget"}
    L.write_json(L.ANALYSIS / "branch_decisions.json", out)
    return out


def main() -> None:
    inv = S.load_inventory()
    metrics_rows()
    contrasts()
    function_trace(inv)
    cases(inv)
    d = decision()
    print(json.dumps(d, indent=1), flush=True)


if __name__ == "__main__":
    main()
