"""Rule discovery at the frozen epoch-60 prefix.

No Valid label, prediction or error is read here.  The candidate library is
built from Train structure only and frozen (with a hash) *before* any gradient
is computed.  The discovery analysis uses the label-blind A/B Train halves; the
C half is used once, as the declared low-cost probe gate.

For a candidate q the D-gradient of the mean raw-L1 loss is, at D = 0,

    G(q) = (1/N) sum_b (dL/dc_b) outer (t_b z_b)

where ``z_b`` is the 80-d local composer activation, ``dL/dc_b`` comes from one
backward per batch, and ``t_b = (q_b - p)/sqrt(p(1-p))``.  The implementation
validates this analytic accumulation against ``autograd`` on real batches.
"""

from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F

import sfd_common as C
import sfd_data as D
import sfd_model as M
import sfd_train as T
import ad_common as AC
import ad_data as AD
import ad_train as AT
import dcc_models as DM

EPS = 1e-12


# ---------------------------------------------------------------------------
# gradient accumulation
# ---------------------------------------------------------------------------


def _install_hooks(model):
    cap: dict[str, Any] = {}

    def pre(_module, inputs):
        cap["z"] = inputs[0]

    def post(_module, _inputs, output):
        cap["c"] = output

    h1 = model.local_composer.lins[1].register_forward_pre_hook(pre)
    h2 = model.local_composer.lins[1].register_forward_hook(post)
    return cap, (h1, h2)


def accumulate_candidate_gradients(model, desc: Mapping[str, Any], rules: Sequence[Mapping[str, Any]],
                                   rows: np.ndarray, cache: Mapping[str, Any], device,
                                   *, p: float, batch_size: int = 256) -> dict[str, Any]:
    """Return G(q) for every rule: [K, 96, 80] float64 on CPU."""
    norm = math.sqrt(p * (1.0 - p))
    masks = np.stack([D.apply_rule(desc, r) for r in rules], 0)  # [K, E]
    k_count = len(rules)
    G = torch.zeros((k_count, M.WIDTH, M.LOCAL_HIDDEN), dtype=torch.float64)
    model.eval()
    cap, handles = _install_hooks(model)
    rows = np.asarray(rows, dtype=np.int64)
    n_total = int(len(rows))
    seen = 0
    per_batch = []
    try:
        for start in range(0, n_total, int(batch_size)):
            chunk = rows[start:start + int(batch_size)]
            batch = AT._to_device(T.make_collate(None)(cache, chunk, "P3N", valid=True), device)
            target = torch.as_tensor(np.asarray(cache["labels"])[chunk],
                                     dtype=torch.float32, device=device)
            pred = model(batch)
            loss = F.l1_loss(pred.view(-1), target.view(-1))
            c = cap["c"]
            z = cap["z"].detach()
            u = torch.autograd.grad(loss, c)[0].detach()  # d mean-batch loss / d c_b
            bond_idx, _, _, _ = AT._ranges(np.asarray(cache["bond_ptr"]), chunk)
            mb = masks[:, bond_idx]  # [K, Bb]
            tt = (mb.astype(np.float32) - float(p)) / norm
            t_t = torch.from_numpy(tt).to(device)
            weight = float(len(chunk)) / float(n_total)
            for k in range(k_count):
                G[k] += weight * torch.einsum(
                    "bi,bj->ij",
                    (u * t_t[k].unsqueeze(1)).double(),
                    z.double(),
                ).cpu()
            seen += len(chunk)
            per_batch.append({"n_molecules": int(len(chunk)), "loss": float(loss.detach())})
    finally:
        for h in handles:
            h.remove()
    return {
        "G": G.numpy(),
        "n_molecules": int(seen),
        "n_bond_instances": int(sum(int(r["train"]["n_pos_bonds"]) for r in rules)),
        "batch_losses": per_batch,
        "p": float(p),
        "t_norm": float(norm),
    }


def scores_from_gradients(GA: np.ndarray, GB: np.ndarray) -> np.ndarray:
    ga = np.asarray(GA, dtype=np.float64)
    gb = np.asarray(GB, dtype=np.float64)
    num = np.sum(ga * gb, axis=(1, 2))
    den = np.maximum(np.linalg.norm(ga, axis=(1, 2)), np.linalg.norm(gb, axis=(1, 2)))
    return num / (den + EPS)


# ---------------------------------------------------------------------------
# analytic vs autograd
# ---------------------------------------------------------------------------


def autograd_vs_analytic(prefix_model, prefix_state, desc, rules, rows, cache, device,
                         *, p: float, n_rules: int = 3, batch_size: int = 128) -> dict[str, Any]:
    """Compare dL/dD from the SFD model with the analytic outer-product form."""
    batch = AT._to_device(T.make_collate(None)(cache, np.asarray(rows), "P3N", valid=True), device)
    target = torch.as_tensor(np.asarray(cache["labels"])[np.asarray(rows)],
                             dtype=torch.float32, device=device)
    # Analytic state at D = 0 from the native prefix model.
    prefix_model.eval()
    cap, handles = _install_hooks(prefix_model)
    try:
        pred = prefix_model(batch)
        loss = F.l1_loss(pred.view(-1), target.view(-1))
        u = torch.autograd.grad(loss, cap["c"])[0].detach()
        z = cap["z"].detach()
    finally:
        for h in handles:
            h.remove()
    bond_idx, _, _, _ = AT._ranges(np.asarray(cache["bond_ptr"]), np.asarray(rows))
    norm = math.sqrt(p * (1.0 - p))
    out = []
    for i in range(min(n_rules, len(rules))):
        rule = rules[i]
        q = D.apply_rule(desc, rule)[bond_idx].astype(np.float32)
        t = torch.from_numpy((q - float(p)) / norm).to(device)
        G_analytic = torch.einsum("bi,bj->ij", u * t.unsqueeze(1), z)
        sfd, _ = M.build_initial_sfd(AD.load_norm(), C.SEED)
        sfd.to(device)
        M.load_base_state(sfd, prefix_state, device)
        with torch.no_grad():
            sfd.D.zero_()
        sfd.train()
        b = dict(batch)
        b["t_bond"] = t
        sfd.zero_grad()
        loss2 = F.l1_loss(sfd(b).view(-1), target.view(-1))
        loss2.backward()
        g_auto = sfd.D.grad.detach()
        diff = (G_analytic - g_auto)
        rel = float(diff.norm().item() / (G_analytic.norm().item() + EPS))
        out.append({
            "rule_key": rule["key"],
            "max_abs_diff": float(diff.abs().max().item()),
            "relative_frobenius_diff": rel,
            "analytic_norm": float(G_analytic.norm().item()),
            "autograd_norm": float(g_auto.norm().item()),
            "ok": bool(rel < 1e-6),
        })
    return {"checks": out, "rows": int(len(rows)), "all_ok": bool(all(x["ok"] for x in out))}


# ---------------------------------------------------------------------------
# C probe
# ---------------------------------------------------------------------------


def probe_update(GA: np.ndarray, GB: np.ndarray, n_a: int, n_b: int,
                 b_weight: torch.Tensor) -> dict[str, Any]:
    gab = (int(n_a) * np.asarray(GA, np.float64) + int(n_b) * np.asarray(GB, np.float64)) \
        / float(int(n_a) + int(n_b))
    gab_t = torch.from_numpy(gab)
    bnorm = float(torch.linalg.vector_norm(b_weight.detach().double()).item())
    gnorm = float(torch.linalg.vector_norm(gab_t).item())
    if gnorm == 0.0:
        raise RuntimeError("combined A/B gradient is exactly zero")
    d_probe = (-0.01 * bnorm * gab_t / gnorm).float()
    return {
        "G_AB": gab,
        "B_frobenius_norm": bnorm,
        "G_AB_frobenius_norm": gnorm,
        "D_probe": d_probe,
        "D_probe_frobenius_norm": float(torch.linalg.vector_norm(d_probe.double()).item()),
        "predicted_direction_dot": float(torch.sum(d_probe.double() * gab_t).item()),
    }


def evaluate_with_d(sfd_model, d_value: torch.Tensor, cache, rows, t_per_bond,
                    device, batch_size: int = 256) -> float:
    m = copy.deepcopy(sfd_model)
    with torch.no_grad():
        m.D.copy_(d_value.to(device))
    _, mae = T._evaluate(m, cache, np.asarray(rows), T.make_collate(t_per_bond), device,
                         batch_size=batch_size)
    return float(mae)


# ---------------------------------------------------------------------------
# control matching
# ---------------------------------------------------------------------------


def _hist_hits(mask: np.ndarray, bond_mol: np.ndarray, n_mol: int, cap: int = 10) -> np.ndarray:
    hits = np.bincount(bond_mol[np.asarray(mask)], minlength=int(n_mol))
    h = np.bincount(np.minimum(hits, cap), minlength=cap + 1).astype(np.float64)
    return h / max(h.sum(), 1.0)


def match_control(library: Mapping[str, Any], desc: Mapping[str, Any], qstar: Mapping[str, Any],
                  *, max_frac_diff_preferred: float = 0.05,
                  max_frac_diff_hard: float = 0.10,
                  max_jaccard: float = 0.95) -> dict[str, Any]:
    """Deterministic label-free control selection (declared before discovery)."""
    rules = library["rules"]
    qs = D.apply_rule(desc, qstar)
    qs_comp = ~qs
    pos_s = float(qstar["train"]["pos_bond_fraction"])
    sup_pos_s = int(qstar["train"]["n_pos_molecules"])
    sup_neg_s = int(qstar["train"]["n_neg_molecules"])
    bond_mol = desc["bond_mol"]
    n_mol = int(desc["n_molecules"])
    hist_s = _hist_hits(qs, bond_mol, n_mol)
    candidates = []
    for rule in rules:
        if rule["key"] == qstar["key"]:
            continue
        mask = D.apply_rule(desc, rule)
        if np.array_equal(mask, qs_comp):
            continue
        inter = int(np.logical_and(mask, qs).sum())
        union = int(np.logical_or(mask, qs).sum())
        jac = inter / max(union, 1)
        dfrac = abs(float(rule["train"]["pos_bond_fraction"]) - pos_s)
        dsup = abs(int(rule["train"]["n_pos_molecules"]) - sup_pos_s) + \
            abs(int(rule["train"]["n_neg_molecules"]) - sup_neg_s)
        hist = _hist_hits(mask, bond_mol, n_mol)
        hist_l1 = float(np.abs(hist - hist_s).sum())
        candidates.append({
            "key": rule["key"],
            "family": rule["family"],
            "family_mismatch": int(rule["family"] != qstar["family"]),
            "pos_bond_fraction": float(rule["train"]["pos_bond_fraction"]),
            "n_pos_molecules": int(rule["train"]["n_pos_molecules"]),
            "n_neg_molecules": int(rule["train"]["n_neg_molecules"]),
            "abs_pos_fraction_diff": float(dfrac),
            "support_l1": int(dsup),
            "jaccard": float(jac),
            "hit_hist_l1": float(hist_l1),
            "is_complement": False,
            "near_duplicate": bool(jac >= max_jaccard),
            "within_preferred_tolerance": bool(dfrac <= max_frac_diff_preferred),
            "within_hard_tolerance": bool(dfrac <= max_frac_diff_hard),
        })
    eligible = [c for c in candidates
                if c["within_hard_tolerance"] and not c["near_duplicate"]]
    # Candidates inside the preferred 0.05 band always outrank the extended
    # (0.05, 0.10] band; the actual imbalance is recorded either way.
    eligible.sort(key=lambda c: (0 if c["within_preferred_tolerance"] else 1,
                                 c["abs_pos_fraction_diff"], c["support_l1"],
                                 c["family_mismatch"], c["hit_hist_l1"], c["key"]))
    return {
        "rule": None if not eligible else eligible[0],
        "eligible": eligible,
        "n_candidates": len(candidates),
        "n_eligible": len(eligible),
        "criteria": {
            "hard": f"not q*, not complement, Jaccard < {max_jaccard}, "
                    f"|positive bond fraction difference| <= {max_frac_diff_hard}",
            "preferred": f"|positive bond fraction difference| <= {max_frac_diff_preferred}",
            "rank": "(preferred band first, abs positive fraction difference, both-side "
                    "support L1, family mismatch, per-molecule hit-count L1, canonical key)",
            "uses_gradients_or_labels": False,
            "tolerance_amendment": "AMENDMENT.md: 0.05 preferred, 0.10 hard fallback "
                                   "with the actual imbalance recorded",
        },
        "actual_imbalance": None if not eligible else {
            "abs_pos_fraction_diff": eligible[0]["abs_pos_fraction_diff"],
            "support_l1": eligible[0]["support_l1"],
            "jaccard": eligible[0]["jaccard"],
            "hit_hist_l1": eligible[0]["hit_hist_l1"],
            "family_mismatch": bool(eligible[0]["family_mismatch"]),
            "preferred_tolerance_met": bool(eligible[0]["within_preferred_tolerance"]),
            "tolerance_band": ("preferred_0.05" if eligible[0]["within_preferred_tolerance"]
                               else "extended_0.10"),
        },
    }


# ---------------------------------------------------------------------------
# stage entry points
# ---------------------------------------------------------------------------


def stage_rules(*, limit_molecules: int | None = None) -> dict[str, Any]:
    """Build and freeze the Train-only candidate library (no labels, no grads)."""
    train = AD.load_cache("train")
    if limit_molecules is not None:
        raise RuntimeError("the formal ruleset must use the complete Train split")
    desc = D.bond_descriptors(train)
    library = D.freeze_library(desc)
    verify = D.verify_library(desc, library)
    if not verify["ok"]:
        raise RuntimeError(f"frozen library failed re-application: {verify}")
    path = C.ANALYSIS / "ruleset_train_frozen.json"
    sha = D.save_library(path, library)
    record = {
        "schema": "sfd/rules-stage/v1",
        "round_id": C.ROUND_ID,
        "protocol_id": C.PROTOCOL_ID,
        "git": C.git_state(),
        "created": C.utcnow(),
        "train_only": True,
        "labels_read": False,
        "gradients_computed": False,
        "valid_read": False,
        "n_train_molecules": int(library["n_train_molecules"]),
        "n_bond_instances": int(library["n_bond_instances"]),
        "counts": {
            "raw": library["n_raw"],
            "after_dedupe": library["n_after_dedupe"],
            "after_complement": library["n_after_complement"],
            "after_support": library["n_after_support"],
            "frozen": len(library["rules"]),
            "truncated": library["truncated_to_max"],
        },
        "rules": [{"key": r["key"], "family": r["family"], "human": r["human"],
                   "train": r["train"]} for r in library["rules"]],
        "library_sha256": library["sha256"],
        "file_sha256": sha,
        "verify": verify,
        "test_access": C.check_no_test_access("rules stage reads ad_train.pt only"),
    }
    C.write_json(C.ANALYSIS / "rules_stage.json", record)
    C.log(f"[rules] frozen {len(library['rules'])} candidates "
          f"(raw {library['n_raw']} -> support {library['n_after_support']}); "
          f"sha={library['sha256'][:16]}")
    return record


def stage_discover(device, *, prefix_path: Path | None = None,
                   rules_path: Path | None = None,
                   batch_size: int = 256, n_autograd_rules: int = 3) -> dict[str, Any]:
    """Gradient-based rule selection, C probe and matched control."""
    prefix_path = C.RUNS / "prefix_ep60" / "prefix.pt" if prefix_path is None else Path(prefix_path)
    rules_path = C.ANALYSIS / "ruleset_train_frozen.json" if rules_path is None else Path(rules_path)
    library = D.load_library(rules_path)
    stage = C.read_json(C.ANALYSIS / "rules_stage.json")
    if stage["library_sha256"] != library["sha256"]:
        raise RuntimeError("ruleset changed after the freeze record")

    train = AD.load_cache("train")
    desc = D.bond_descriptors(train)
    verify = D.verify_library(desc, library)
    if not verify["ok"]:
        raise RuntimeError(verify)

    prefix = T.load_prefix(prefix_path)
    model, _ = DM.build_model("DCC_L", AD.load_norm(), C.SEED, device, organized_local=True)
    AC.load_state(model, prefix["state_dict"], device)
    model.eval()

    split = D.split_abc(int(train["n_molecules"]))
    split_summary = D.split_abc_summary(split)
    rules = library["rules"]

    # One pass per half; p is fixed by the selected rule *after* selection, but
    # t_b for every candidate uses the candidate's own Train positive fraction
    # only through the (q-p)/sqrt(p(1-p)) scaling.  We compute G(q) with the
    # candidate's own p so that the score compares normalised differentiation
    # directions; this is declared in the protocol.
    per_rule = []
    GA = np.zeros((len(rules), M.WIDTH, M.LOCAL_HIDDEN), dtype=np.float64)
    GB = np.zeros_like(GA)
    for i, rule in enumerate(rules):
        p_i = float(rule["train"]["pos_bond_fraction"])
        acc_a = accumulate_candidate_gradients(model, desc, [rule], split["A"], train, device,
                                               p=p_i, batch_size=batch_size)
        acc_b = accumulate_candidate_gradients(model, desc, [rule], split["B"], train, device,
                                               p=p_i, batch_size=batch_size)
        GA[i] = acc_a["G"][0]
        GB[i] = acc_b["G"][0]
        per_rule.append({
            "key": rule["key"],
            "p": p_i,
            "t_norm": acc_a["t_norm"],
            "n_A": acc_a["n_molecules"],
            "n_B": acc_b["n_molecules"],
        })
    scores = scores_from_gradients(GA, GB)
    order = sorted(range(len(rules)), key=lambda i: (-float(scores[i]), rules[i]["key"]))
    best_i = order[0]
    qstar = rules[best_i]
    p_star = float(qstar["train"]["pos_bond_fraction"])

    score_rows = []
    for i, rule in enumerate(rules):
        score_rows.append({
            "key": rule["key"],
            "family": rule["family"],
            "human": rule["human"],
            "p": float(rule["train"]["pos_bond_fraction"]),
            "train_pos_bond_fraction": rule["train"]["pos_bond_fraction"],
            "GA_frobenius": float(np.linalg.norm(GA[i])),
            "GB_frobenius": float(np.linalg.norm(GB[i])),
            "score": float(scores[i]),
            "selected": bool(i == best_i),
        })

    # Analytic-vs-autograd validation on a real A batch.
    auto = autograd_vs_analytic(model, prefix["state_dict"], desc, rules, split["A"][:128],
                                train, device, p=float(rules[0]["train"]["pos_bond_fraction"]),
                                n_rules=n_autograd_rules)
    if not auto["all_ok"]:
        raise RuntimeError(f"analytic gradient does not match autograd: {auto}")

    # The probe's q* is re-evaluated with its own p.
    probe = probe_update(GA[best_i], GB[best_i], len(split["A"]), len(split["B"]),
                         model.local_composer.lins[1].weight)
    sfd, _ = M.build_initial_sfd(AD.load_norm(), C.SEED)
    sfd.to(device)
    M.load_base_state(sfd, prefix["state_dict"], device)
    with torch.no_grad():
        sfd.D.zero_()
    sfd.eval()
    t_star = D.rule_t(desc, qstar, p_star, math.sqrt(p_star * (1.0 - p_star)))
    collate_star = T.make_collate(t_star)
    c_rows = split["C"]
    base_c = float(T._evaluate(sfd, train, c_rows, collate_star, device, batch_size=batch_size)[1])
    probe_c = evaluate_with_d(sfd, probe["D_probe"], train, c_rows, t_star, device,
                              batch_size=batch_size)
    # D=0 identity check on the real C rows against the native prefix weights.
    native_c = float(T._evaluate(model, train, c_rows, T.make_collate(None), device,
                                 batch_size=batch_size)[1])
    delta_c = float(probe_c - base_c)
    gate = {
        "all_candidate_scores_nonpositive": bool(np.all(scores <= 0.0)),
        "best_score": float(scores[best_i]),
        "probe_base_C_mae": base_c,
        "probe_updated_C_mae": probe_c,
        "probe_delta_C_mae": delta_c,
        "probe_decreases_C": bool(delta_c < 0.0),
        "d0_native_vs_sfd_C_abs_diff": float(abs(base_c - native_c)),
        "d0_C_identity_ok": bool(abs(base_c - native_c) < 1e-6),
    }
    gate["ok"] = bool(not gate["all_candidate_scores_nonpositive"]
                      and gate["probe_decreases_C"] and gate["d0_C_identity_ok"])

    match = match_control(library, desc, qstar)
    qctrl = None
    if gate["ok"] and match["rule"] is not None:
        qctrl = next(r for r in rules if r["key"] == match["rule"]["key"])

    # Persist gradient matrices for audit/replay.
    np.savez_compressed(C.ANALYSIS / "discovery_gradients.npz",
                        GA=GA.astype(np.float32), GB=GB.astype(np.float32),
                        scores=scores.astype(np.float64),
                        keys=np.asarray([r["key"] for r in rules]))

    selected_doc = {
        "key": qstar["key"],
        "family": qstar["family"],
        "params": qstar["params"],
        "human": qstar["human"],
        "p": p_star,
        "score": float(scores[best_i]),
        "train": qstar["train"],
    }
    result = {
        "schema": "sfd/discovery/v1",
        "round_id": C.ROUND_ID,
        "protocol_id": C.PROTOCOL_ID,
        "git": C.git_state(),
        "created": C.utcnow(),
        "prefix": {
            "path": C.rel(prefix_path),
            "sha256": C.sha256_file(prefix_path),
            "epoch": int(prefix["epoch"]),
            "global_step": int(prefix["global_step"]),
            "initial_state_sha256": C.HISTORY["initial_state_sha256"],
        },
        "library_sha256": library["sha256"],
        "library_file_sha256": C.sha256_file(rules_path),
        "split": split_summary,
        "split_usage": {
            "A": "gradient G_A only",
            "B": "gradient G_B only",
            "C": "single fixed-norm probe gate only",
            "valid_used_for_selection": False,
            "labels_used_for_selection": "real raw-y L1 on A/B only, as the discovery objective",
        },
        "score_definition": ("dot(G_A, G_B) / (max(||G_A||, ||G_B||) + eps) with "
                             "per-candidate p and t_b=(q_b-p)/sqrt(p(1-p))"),
        "scores": score_rows,
        "selected": selected_doc,
        "autograd_check": auto,
        "probe": {
            "B_frobenius_norm": probe["B_frobenius_norm"],
            "G_AB_frobenius_norm": probe["G_AB_frobenius_norm"],
            "D_probe_frobenius_norm": probe["D_probe_frobenius_norm"],
            "predicted_direction_dot": probe["predicted_direction_dot"],
            "base_C_mae": base_c,
            "updated_C_mae": probe_c,
            "delta_C_mae": delta_c,
        },
        "gate": gate,
        "status": "SPLIT_PROPOSAL_SIGNAL" if gate["ok"] else "NO_SPLIT_PROPOSAL_SIGNAL",
        "control": None,
    }
    if gate["ok"]:
        result["control"] = None if match["rule"] is None else {
            "key": qctrl["key"],
            "family": qctrl["family"],
            "params": qctrl["params"],
            "human": qctrl["human"],
            "p": float(qctrl["train"]["pos_bond_fraction"]),
            "train": qctrl["train"],
            "match": match["actual_imbalance"],
            "selection": match["criteria"],
        }
        result["control_blocker"] = match["rule"] is None
        result["control_match_diagnostics"] = {
            "n_candidates": match["n_candidates"],
            "n_eligible": match["n_eligible"],
            "eligible": match["eligible"],
        }

    C.write_json(C.ANALYSIS / "rule_discovery.json", result)

    if gate["ok"] and qctrl is not None:
        frozen = {
            "schema": "sfd/ruleset-frozen/v1",
            "round_id": C.ROUND_ID,
            "protocol_id": C.PROTOCOL_ID,
            "created": C.utcnow(),
            "library": library,
            "selected": selected_doc,
            "control": result["control"],
            "discovery_gate": gate,
            "discovery_sha256": C.sha256_file(C.ANALYSIS / "rule_discovery.json"),
        }
        frozen["sha256"] = C.sha256_json({k: v for k, v in frozen.items() if k != "sha256"})
        C.write_json(C.ANALYSIS / "ruleset_frozen.json", frozen)
        C.log(f"[discover] q*={qstar['key']} score={scores[best_i]:.6g}; "
              f"probe dC={delta_c:+.6f}; q_ctrl={qctrl['key']}")
    else:
        C.log(f"[discover] gate failed ({gate}); no frozen SFD/CTRL ruleset written")
    return result
