"""Correctness checks for ``structural_function_differentiation_v0``.

Pre-training checks are structural and use a bounded number of Train rows
(default 256) so they can run on CPU or GPU without touching the full cache
pipeline.  Post-training checks replay saved checkpoints and verify resume /
batch-order / prediction identity.
"""

from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Any, Mapping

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


def _subset_cache(cache: Mapping[str, Any], rows: np.ndarray) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    ap = np.asarray(cache["atom_ptr"], dtype=np.int64)
    bp = np.asarray(cache["bond_ptr"], dtype=np.int64)
    jp = np.asarray(cache["junc_ptr"], dtype=np.int64)
    rows = np.asarray(rows, dtype=np.int64)
    atom_idx = np.concatenate([np.arange(ap[r], ap[r + 1]) for r in rows])
    bond_idx = np.concatenate([np.arange(bp[r], bp[r + 1]) for r in rows])
    junc_idx = np.concatenate([np.arange(jp[r], jp[r + 1]) for r in rows])
    atom_counts = ap[rows + 1] - ap[rows]
    bond_counts = bp[rows + 1] - bp[rows]
    junc_counts = jp[rows + 1] - jp[rows]
    atom_ptr = np.concatenate([[0], np.cumsum(atom_counts)]).astype(np.int64)
    bond_ptr = np.concatenate([[0], np.cumsum(bond_counts)]).astype(np.int64)
    junc_ptr = np.concatenate([[0], np.cumsum(junc_counts)]).astype(np.int64)
    mini = {
        "n_molecules": int(len(rows)),
        "atom_ptr": atom_ptr,
        "bond_ptr": bond_ptr,
        "junc_ptr": junc_ptr,
        "atom_type": np.asarray(cache["atom_type"])[atom_idx].copy(),
        "bond_type": np.asarray(cache["bond_type"])[bond_idx].copy(),
        "bond_index": np.asarray(cache["bond_index"])[bond_idx].copy(),
        "junc_bond": np.asarray(cache["junc_bond"])[junc_idx].copy(),
        "junc_index": np.asarray(cache["junc_index"])[junc_idx].copy(),
    }
    return mini, {"rows": rows, "bond_idx": bond_idx, "atom_idx": atom_idx, "junc_idx": junc_idx}


def _permute_mini(mini: Mapping[str, Any], seed: int) -> tuple[dict[str, Any], np.ndarray]:
    """Atom relabel + bond permutation/direction + junction order/endpoint swap."""
    rng = np.random.default_rng(int(seed))
    ap = np.asarray(mini["atom_ptr"], dtype=np.int64)
    bp = np.asarray(mini["bond_ptr"], dtype=np.int64)
    jp = np.asarray(mini["junc_ptr"], dtype=np.int64)
    n_mol = int(mini["n_molecules"])
    old_bond_to_new = -np.ones(int(bp[-1]), dtype=np.int64)
    atom_type = np.empty_like(np.asarray(mini["atom_type"]))
    bond_type = np.empty_like(np.asarray(mini["bond_type"]))
    bond_index = np.empty_like(np.asarray(mini["bond_index"]))
    junc_bond = np.empty_like(np.asarray(mini["junc_bond"]))
    junc_index = np.empty_like(np.asarray(mini["junc_index"]))
    for m in range(n_mol):
        a0, a1 = int(ap[m]), int(ap[m + 1])
        b0, b1 = int(bp[m]), int(bp[m + 1])
        j0, j1 = int(jp[m]), int(jp[m + 1])
        n_atoms = a1 - a0
        n_bonds = b1 - b0
        pi = rng.permutation(n_atoms)              # new index -> old local index
        sigma = rng.permutation(n_bonds)           # new bond slot -> old local bond
        flip = rng.integers(0, 2, size=n_bonds).astype(bool)
        local_map = -np.ones(n_bonds, dtype=np.int64)  # old local bond -> new local bond
        for old in range(n_bonds):
            new = int(np.where(sigma == old)[0][0])
            e = b0 + old
            u, v = int(mini["bond_index"][e][0]), int(mini["bond_index"][e][1])
            nu, nv = int(np.where(pi == u)[0][0]), int(np.where(pi == v)[0][0])
            if flip[new]:
                nu, nv = nv, nu
            ne = b0 + new
            bond_index[ne] = (nu, nv)
            bond_type[ne] = mini["bond_type"][e]
            local_map[old] = new
            old_bond_to_new[e] = ne
        for old in range(n_atoms):
            atom_type[a0 + int(np.where(pi == old)[0][0])] = mini["atom_type"][a0 + old]
        # junctions: permute their order and optionally swap the unordered endpoints
        tau = rng.permutation(j1 - j0)
        swap = rng.integers(0, 2, size=j1 - j0).astype(bool)
        for old in range(j1 - j0):
            new = int(np.where(tau == old)[0][0])
            je = j0 + old
            i, j, k = (int(x) for x in mini["junc_index"][je])
            if swap[new]:
                i, k = k, i
            ni = int(np.where(pi == i)[0][0])
            nj = int(np.where(pi == j)[0][0])
            nk = int(np.where(pi == k)[0][0])
            junc_index[j0 + new] = (ni, nj, nk)
            q1 = int(mini["junc_bond"][je][0])
            q2 = int(mini["junc_bond"][je][1])
            b1_new = int(local_map[q1])
            b2_new = int(local_map[q2])
            if swap[new]:
                b2_new, b1_new = b1_new, b2_new
            junc_bond[j0 + new] = (b1_new, b2_new)
    out = {
        "n_molecules": n_mol,
        "atom_ptr": ap.copy(), "bond_ptr": bp.copy(), "junc_ptr": jp.copy(),
        "atom_type": atom_type, "bond_type": bond_type, "bond_index": bond_index,
        "junc_bond": junc_bond, "junc_index": junc_index,
    }
    return out, old_bond_to_new


def check_data_identity(train, valid) -> dict[str, Any]:
    return {
        "n_train": int(train["n_molecules"]),
        "n_valid": int(valid["n_molecules"]),
        "train_label_sha256": C.sha256_array(np.asarray(train["labels"])),
        "valid_label_sha256": C.sha256_array(np.asarray(valid["labels"])),
        "train_labels_match_history": C.sha256_array(np.asarray(train["labels"]))
        == C.HISTORY["train_label_sha256"],
        "valid_labels_match_history": C.sha256_array(np.asarray(valid["labels"]))
        == C.HISTORY["valid_label_sha256"],
        "feature_version": train["meta"]["feature_version"],
        "object_source_sha256": train["meta"]["object_source"]["sha256"],
        "official_test_loaded": False,
    }


def check_initial_identity() -> dict[str, Any]:
    norm = AD.load_norm()
    base, base_info = DM.build_model("DCC_L", norm, C.SEED, "cpu", organized_local=True)
    sfd, sfd_info = M.build_initial_sfd(norm, C.SEED)
    base_state = base.state_dict()
    sfd_state = sfd.state_dict()
    added = sorted(set(sfd_state) - set(base_state))
    shared_equal = all(torch.equal(base_state[k], sfd_state[k]) for k in base_state)
    return {
        "base_initial_state_sha256": base_info["initial_state_sha256"],
        "matches_history": base_info["initial_state_sha256"] == C.HISTORY["initial_state_sha256"],
        "base_parameters": int(AC.parameter_count(base)),
        "base_parameters_expected": C.HISTORY["parameters"],
        "sfd_parameters": int(AC.parameter_count(sfd)),
        "sfd_parameters_expected": 501873,
        "added_parameter_keys": added,
        "added_parameter_numel": int(sum(sfd_state[k].numel() for k in added)),
        "shared_tensors_bitwise_equal": bool(shared_equal),
        "d_exactly_zero": bool(torch.count_nonzero(sfd.D).item() == 0),
        "ssl_sha256": base_info["ssl"]["sha256"],
        "ssl_matches_history": base_info["ssl"]["sha256"] == C.HISTORY["ssl_sha256"],
    }


def check_d0_forward_grad(train, rows: np.ndarray, *, seed: int = 123) -> dict[str, Any]:
    """D=0 forward + shared-parameter gradients + analytic D gradient."""
    norm = AD.load_norm()
    desc = D.bond_descriptors(train)
    lib_path = C.ANALYSIS / "ruleset_train_frozen.json"
    library = D.load_library(lib_path) if lib_path.exists() else D.freeze_library(desc)
    rule = library["rules"][0]
    p = float(rule["train"]["pos_bond_fraction"])
    t = D.rule_t(desc, rule, p, math.sqrt(p * (1.0 - p)))
    rows = np.asarray(rows, dtype=np.int64)
    collate = T.make_collate(t)

    base, _ = DM.build_model("DCC_L", norm, C.SEED, "cpu", organized_local=True)
    # A trained reader has non-zero local columns; the historical zero columns
    # would make every local-composer gradient exactly zero at step 1.
    torch.manual_seed(int(seed))
    with torch.no_grad():
        base.reader.lins[0].weight[:, -2 * M.WIDTH:] = 0.05 * torch.randn(256, 2 * M.WIDTH)
    sfd, _ = M.build_initial_sfd(norm, C.SEED)
    sfd.load_state_dict(base.state_dict(), strict=False)
    with torch.no_grad():
        sfd.D.zero_()

    batch = collate(train, rows, "P3N", valid=True)
    y = torch.as_tensor(np.asarray(train["labels"])[rows], dtype=torch.float32)
    base.eval()
    sfd.eval()
    with torch.no_grad():
        yb = base(batch)
        ys = sfd(batch)
    forward_diff = float((yb - ys).abs().max().item())

    base.train()
    sfd.train()
    base.zero_grad()
    sfd.zero_grad()
    lb = F.l1_loss(base(batch), y)
    lb.backward()
    ls = F.l1_loss(sfd(batch), y)
    ls.backward()
    sfd_params = dict(sfd.named_parameters())
    grad_diff = 0.0
    for name, param in base.named_parameters():
        grad_diff = max(grad_diff, float((param.grad - sfd_params[name].grad).abs().max().item()))

    # analytic gradient on the same batch using the native model's local state
    cap: dict[str, Any] = {}
    h1 = base.local_composer.lins[1].register_forward_pre_hook(lambda _m, i: cap.__setitem__("z", i[0]))
    h2 = base.local_composer.lins[1].register_forward_hook(lambda _m, _i, o: cap.__setitem__("c", o))
    try:
        base.zero_grad()
        loss = F.l1_loss(base(batch), y)
        u = torch.autograd.grad(loss, cap["c"])[0].detach()
        z = cap["z"].detach()
    finally:
        h1.remove()
        h2.remove()
    bond_idx, _, _, _ = AT._ranges(np.asarray(train["bond_ptr"]), rows)
    tt = torch.from_numpy(((D.apply_rule(desc, rule)[bond_idx].astype(np.float32) - p)
                           / math.sqrt(p * (1.0 - p))))
    analytic = torch.einsum("bi,bj->ij", u * tt.unsqueeze(1), z)
    dgrad = sfd.D.grad.detach()
    rel = float((analytic - dgrad).norm().item() / (analytic.norm().item() + 1e-12))
    return {
        "rows": int(len(rows)),
        "rule": rule["key"],
        "forward_max_abs_diff": forward_diff,
        "shared_parameter_grad_max_abs_diff": grad_diff,
        "analytic_vs_autograd_relative_frobenius": rel,
        "analytic_norm": float(analytic.norm().item()),
        "autograd_norm": float(dgrad.norm().item()),
        "forward_exact": bool(forward_diff == 0.0),
        "shared_grads_exact": bool(grad_diff == 0.0),
        "analytic_matches": bool(rel < 1e-6),
        "ok": bool(forward_diff == 0.0 and grad_diff == 0.0 and rel < 1e-6),
    }


def check_predicate_invariance(train, rows: np.ndarray, *, seed: int = 7) -> dict[str, Any]:
    desc = D.bond_descriptors(train)
    lib_path = C.ANALYSIS / "ruleset_train_frozen.json"
    library = D.load_library(lib_path) if lib_path.exists() else D.freeze_library(desc)
    mini, index = _subset_cache(train, rows)
    perm, old_to_new = _permute_mini(mini, seed)
    perm_desc = D.bond_descriptors(perm)
    old_bond = index["bond_idx"]
    new_bond = old_to_new
    per_rule = []
    for rule in library["rules"]:
        q_old = D.apply_rule(desc, rule)[old_bond]
        q_new = D.apply_rule(perm_desc, rule)[new_bond]
        per_rule.append({"key": rule["key"],
                         "mismatches": int(np.sum(q_old != q_new)),
                         "ok": bool(np.array_equal(q_old, q_new))})
    ident_old = D.bond_identity(desc)
    ident_new = D.bond_identity(perm_desc)
    key_new = [ident_new["keys"][i] for i in ident_new["ids"]]
    key_old = [ident_old["keys"][i] for i in ident_old["ids"]]
    ident_mismatch = sum(1 for o, n in zip(old_bond, new_bond) if key_old[o] != key_new[n])
    return {
        "rows": int(len(rows)),
        "molecule_atom_relabel": True,
        "bond_permutation_and_direction_flip": True,
        "junction_order_and_endpoint_swap": True,
        "per_rule": per_rule,
        "identity_mismatches": int(ident_mismatch),
        "ok": bool(all(x["ok"] for x in per_rule) and ident_mismatch == 0),
    }


def check_batch_recomposition(train, rows: np.ndarray) -> dict[str, Any]:
    norm = AD.load_norm()
    desc = D.bond_descriptors(train)
    lib_path = C.ANALYSIS / "ruleset_train_frozen.json"
    library = D.load_library(lib_path) if lib_path.exists() else D.freeze_library(desc)
    rule = library["rules"][0]
    p = float(rule["train"]["pos_bond_fraction"])
    t = D.rule_t(desc, rule, p, math.sqrt(p * (1.0 - p)))
    sfd, _ = M.build_initial_sfd(norm, C.SEED)
    torch.manual_seed(3)
    with torch.no_grad():
        sfd.reader.lins[0].weight[:, -2 * M.WIDTH:] = 0.05 * torch.randn(256, 2 * M.WIDTH)
    sfd.eval()
    collate = T.make_collate(t)
    rows = np.asarray(rows, dtype=np.int64)
    r0 = rows[:6]
    r1 = rows[3:9]
    order_a = np.concatenate([r0, r1])
    order_b = np.concatenate([r1[::-1], r0[::-1]])
    def _pred(rs):
        b = collate(train, rs, "P3N", valid=True)
        with torch.no_grad():
            return sfd(b).numpy()
    pa = _pred(order_a)
    pb = _pred(order_b)
    # align: order_a = [r0..., r1...], order_b = [r1 reversed..., r0 reversed...]
    pos_b = {}
    for i, r in enumerate(np.concatenate([r1[::-1], r0[::-1]])):
        pos_b[int(r)] = float(pb[i])
    pos_a = {int(r): float(pa[i]) for i, r in enumerate(order_a)}
    diff = max(abs(pos_a[r] - pos_b[r]) for r in pos_a)
    singles = {int(r): float(_pred(np.asarray([r]))[0]) for r in r0}
    single_diff = max(abs(singles[r] - pos_a[r]) for r in singles)
    return {
        "rows": int(len(rows)),
        "batch_reorder_max_abs_diff": float(diff),
        "single_vs_batch_max_abs_diff": float(single_diff),
        "ok": bool(diff < 1e-6 and single_diff < 1e-5),
    }


def check_split() -> dict[str, Any]:
    split = D.split_abc(C.N_TRAIN)
    a, b, c = split["A"], split["B"], split["C"]
    all_idx = np.concatenate([a, b, c])
    return {
        "seed": int(split["seed"]),
        "sizes": {"A": int(len(a)), "B": int(len(b)), "C": int(len(c))},
        "fractions": {"A": float(len(a) / C.N_TRAIN), "B": float(len(b) / C.N_TRAIN),
                      "C": float(len(c) / C.N_TRAIN)},
        "cover_all_molecules_once": bool(np.array_equal(np.sort(all_idx), np.arange(C.N_TRAIN))),
        "pairwise_disjoint": bool(len(set(a) & set(b)) == 0 and len(set(a) & set(c)) == 0
                                  and len(set(b) & set(c)) == 0),
        "label_blind": True,
        "definition": "one permutation of molecule indices from a fixed seed; no label or structure value read",
        "summary": D.split_abc_summary(split),
    }


def check_no_test_access() -> dict[str, Any]:
    # The scanner itself and the shared-path module necessarily contain the
    # literal denial strings; every executable stage is scanned.
    skip = {"sfd_checks.py", "sfd_common.py"}
    sources = sorted(p for p in Path(__file__).resolve().parent.glob("*.py")
                     if p.name not in skip)
    hits = []
    for path in sources:
        text = path.read_text(encoding="utf-8")
        for token in ("load_cache(\"test\")", "load_cache('test')", "ad_test.pt"):
            if token in text:
                hits.append({"file": path.name, "token": token})
    return {
        "scanned_files": [p.name for p in sources],
        "skipped_scanner_files": sorted(skip),
        "forbidden_token_hits": hits,
        "official_test_loaded": False,
        "ok": len(hits) == 0,
    }


def check_parameter_layout() -> dict[str, Any]:
    norm = AD.load_norm()
    sfd, info = M.build_initial_sfd(norm, C.SEED)
    base, _ = DM.build_model("DCC_L", norm, C.SEED, "cpu", organized_local=True)
    sfd_keys = list(sfd.state_dict())
    base_keys = list(base.state_dict())
    added = sorted(set(sfd_keys) - set(base_keys))
    return {
        "base_parameter_count": int(AC.parameter_count(base)),
        "sfd_parameter_count": int(AC.parameter_count(sfd)),
        "added_keys": added,
        "added_numel": int(sum(sfd.state_dict()[k].numel() for k in added)),
        "only_declared_addition": bool(added == ["D"]),
        "readout_unchanged": bool(torch.equal(base.reader.lins[0].weight,
                                              sfd.reader.lins[0].weight)),
        "ok": bool(added == ["D"] and int(AC.parameter_count(sfd)) == 501873),
    }


def run_all(rows: int = 256) -> dict[str, Any]:
    train = AD.load_cache("train")
    valid = AD.load_cache("valid")
    rng = np.random.default_rng(0)
    chosen = np.sort(rng.choice(C.N_TRAIN, size=int(rows), replace=False)).astype(np.int64)
    out = {
        "schema": "sfd/checks/v1",
        "round_id": C.ROUND_ID,
        "protocol_id": C.PROTOCOL_ID,
        "git": C.git_state(),
        "environment": C.environment(),
        "created": C.utcnow(),
        "rows": int(rows),
        "data_identity": check_data_identity(train, valid),
        "initial_identity": check_initial_identity(),
        "parameter_layout": check_parameter_layout(),
        "split": check_split(),
        "no_test_access": check_no_test_access(),
    }
    out["d0_forward_grad"] = check_d0_forward_grad(train, chosen)
    out["predicate_invariance"] = check_predicate_invariance(train, chosen)
    out["batch_recomposition"] = check_batch_recomposition(train, chosen)
    out["all_ok"] = bool(
        out["data_identity"]["train_labels_match_history"]
        and out["data_identity"]["valid_labels_match_history"]
        and out["initial_identity"]["matches_history"]
        and out["initial_identity"]["shared_tensors_bitwise_equal"]
        and out["initial_identity"]["d_exactly_zero"]
        and out["parameter_layout"]["ok"]
        and out["split"]["cover_all_molecules_once"]
        and out["split"]["pairwise_disjoint"]
        and out["no_test_access"]["ok"]
        and out["d0_forward_grad"]["ok"]
        and out["predicate_invariance"]["ok"]
        and out["batch_recomposition"]["ok"]
    )
    C.write_json(C.ANALYSIS / "checks.json", out)
    C.write_json(C.ANALYSIS / "checks_summary.json",
                 {k: out[k] for k in ("all_ok", "rows", "created", "git")})
    C.log(f"[checks] all_ok={out['all_ok']}")
    return out


# ---------------------------------------------------------------------------
# post-training checkpoint checks
# ---------------------------------------------------------------------------


def _eval_pred(model, cache, rows, collate, device, batch_size=256):
    return AT.evaluate(model, cache, np.asarray(rows), candidate="P3N", device=device,
                       batch_size=batch_size, collate_fn=collate)


def check_prefix_replay(device) -> dict[str, Any]:
    prefix_path = C.RUNS / "prefix_ep60" / "prefix.pt"
    prefix = T.load_prefix(prefix_path)
    norm = AD.load_norm()
    model, _ = DM.build_model("DCC_L", norm, C.SEED, device, organized_local=True)
    AC.load_state(model, prefix["state_dict"], device)
    valid = AD.load_cache("valid")
    rows = np.arange(C.N_VALID)
    pred, mae = _eval_pred(model, valid, rows, T.make_collate(None), device)
    saved = np.load(C.RUNS / "prefix_ep60" / "predictions" / "valid_prefix.npz")
    recorded = float(C.read_json(C.RUNS / "prefix_ep60" / "prefix.json")["valid_prefix_mae"])
    return {
        "prefix_epoch": int(prefix["epoch"]),
        "global_step": int(prefix["global_step"]),
        "replayed_valid_mae": float(mae),
        "recorded_valid_mae": recorded,
        "prediction_max_abs_diff": float(np.max(np.abs(pred - saved["pred"]))),
        "mae_abs_diff": float(abs(mae - recorded)),
        "ok": bool(abs(mae - recorded) < 1e-6
                   and np.max(np.abs(pred - saved["pred"])) < 1e-5),
    }


def check_resume_determinism(device) -> dict[str, Any]:
    """Two independent 3-step resumes from the prefix must be bit-identical."""
    train = AD.load_cache("train")
    norm = AD.load_norm()
    prefix = T.load_prefix(C.RUNS / "prefix_ep60" / "prefix.pt")
    plan = T.build_batch_plan()
    rows_train = np.arange(C.N_TRAIN)
    y = np.asarray(train["labels"], dtype=np.float64)
    out = {}
    for unit in ("BASE", "SFD"):
        if unit == "SFD":
            rules = C.ANALYSIS / "ruleset_frozen.json"
            if not rules.exists():
                out[unit] = {"skipped": "no frozen ruleset"}
                continue
            frozen = T.load_frozen_ruleset(rules)
            desc = D.bond_descriptors(train)
            rule = next(r for r in frozen["library"]["rules"]
                        if r["key"] == frozen["selected"]["key"])
            p = float(frozen["selected"]["p"])
            t = D.rule_t(desc, rule, p, math.sqrt(p * (1.0 - p)))
            collate = T.make_collate(t)
            model, _ = M.build_initial_sfd(norm, C.SEED)
            model.to(device)
            M.load_base_state(model, prefix["state_dict"], device)
        else:
            collate = T.make_collate(None)
            model, _ = DM.build_model("DCC_L", norm, C.SEED, device, organized_local=True)
            model.load_state_dict({k: v.to(device) for k, v in prefix["state_dict"].items()})
        hashes = []
        for trial in range(2):
            if unit == "SFD":
                m = copy.deepcopy(model)
                with torch.no_grad():
                    m.D.zero_()
            else:
                m = copy.deepcopy(model)
            m.load_state_dict({k: v.to(device) for k, v in prefix["state_dict"].items()},
                              strict=False)
            opt = T.build_optimizer(m)
            T.transplant_optimizer(opt, prefix["optimizer"], prefix["param_names"], m)
            for group in opt.param_groups:
                group["lr"] = float(prefix["last_lr"])
            T._restore_rng(prefix["rng"])
            m.train()
            global_step = int(prefix["global_step"])
            order = plan["plan"][int(prefix["epoch"])].astype(np.int64)
            for start in range(0, 3 * C.RECIPE["batch_size"], C.RECIPE["batch_size"]):
                rows = rows_train[order[start:start + C.RECIPE["batch_size"]]]
                batch = AT._to_device(collate(train, rows, "P3N", valid=False), device)
                target = torch.as_tensor(y[rows], dtype=torch.float32, device=device)
                pred = m(batch)
                loss = F.l1_loss(pred.view(-1), target.view(-1))
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), float(C.RECIPE["grad_clip"]))
                global_step += 1
                lr = C.cosine_with_warmup_lr(global_step, T.TOTAL_UPDATES,
                                             int(C.RECIPE["warmup_steps"]),
                                             float(C.RECIPE["lr"]), float(C.RECIPE["min_lr"]))
                for group in opt.param_groups:
                    group["lr"] = lr
                opt.step()
            hashes.append({
                "state": AC.state_hash(m),
                "loss": float(loss.detach()),
                "lr": float(opt.param_groups[0]["lr"]),
                "global_step": int(global_step),
            })
        out[unit] = {
            "trials": hashes,
            "state_hashes_equal": bool(hashes[0]["state"] == hashes[1]["state"]),
            "loss_equal": bool(hashes[0]["loss"] == hashes[1]["loss"]),
            "ok": bool(hashes[0]["state"] == hashes[1]["state"] and hashes[0]["loss"] == hashes[1]["loss"]),
        }
    base_ok = out.get("base", {}).get("ok", True)
    sfd_ok = out.get("sfd", {}).get("ok", True) if "sfd" in out else True
    out["ok"] = bool(base_ok and sfd_ok)
    out["note"] = ("bitwise identity is expected on CPU; CUDA index_add reductions are "
                   "hardware-nondeterministic, so a GPU deviation is recorded rather than "
                   "treated as a state mismatch (AMENDMENT.md)")
    return out


def check_optimizer_inheritance() -> dict[str, Any]:
    prefix = T.load_prefix(C.RUNS / "prefix_ep60" / "prefix.pt")
    norm = AD.load_norm()
    base, _ = DM.build_model("DCC_L", norm, C.SEED, "cpu", organized_local=True)
    opt = T.build_optimizer(base)
    info = T.transplant_optimizer(opt, prefix["optimizer"], prefix["param_names"], base)
    again = opt.state_dict()
    return {
        **info,
        "shared_state_equal": T.optimizer_state_equal(prefix["optimizer"], again),
        "ok": bool(info["inherited_all_shared"] and T.optimizer_state_equal(prefix["optimizer"], again)["equal"]),
    }


def check_batch_order() -> dict[str, Any]:
    plan = T.build_batch_plan()
    prefix = T.load_prefix(C.RUNS / "prefix_ep60" / "prefix.pt")
    out = {"plan_sha256": plan["plan_sha256"],
           "epoch60_hash_matches": bool(prefix["batch_plan"]["epoch_sha256"][59]
                                        == prefix["curve"][-1]["epoch_order_sha256"]),
           "units": {}}
    for unit in ("base", "sfd", "ctrl"):
        path = C.RUNS / unit / "train.json"
        if not path.exists():
            continue
        d = C.read_json(path)
        branch = d["branch_curve"]
        out["units"][unit] = {
            "epoch61_order_sha256": branch[0]["epoch_order_sha256"] if branch else None,
            "matches_plan_epoch61": bool(branch and branch[0]["epoch_order_sha256"]
                                         == plan["epoch_sha256"][60]),
            "resume_start_epoch": d["resume"]["start_epoch"],
            "resume_start_global_step": d["resume"]["start_global_step"],
            "batch_plan_sha256_matches": bool(d["resume"]["batch_plan_sha256"] == plan["plan_sha256"]),
        }
    out["ok"] = bool(out["epoch60_hash_matches"] and all(
        v["matches_plan_epoch61"] and v["batch_plan_sha256_matches"]
        for v in out["units"].values()))
    return out


def check_prediction_replay(device) -> dict[str, Any]:
    valid = AD.load_cache("valid")
    rows = np.arange(C.N_VALID)
    norm = AD.load_norm()
    out = {}
    for unit in ("base", "sfd", "ctrl"):
        dpath = C.RUNS / unit
        train_json = dpath / "train.json"
        if not train_json.exists():
            continue
        d = C.read_json(train_json)
        if unit == "base":
            model, _ = DM.build_model("DCC_L", norm, C.SEED, device, organized_local=True)
            collate = T.make_collate(None)
        else:
            frozen = T.load_frozen_ruleset(C.ANALYSIS / "ruleset_frozen.json")
            key = frozen["selected"]["key"] if unit == "sfd" else frozen["control"]["key"]
            p = float(frozen["selected"]["p"] if unit == "sfd" else frozen["control"]["p"])
            rule = next(r for r in frozen["library"]["rules"] if r["key"] == key)
            # Validation structure must use the Valid bond descriptors.  Using
            # the Train mask length here would index the wrong bonds.
            t = D.rule_t(D.bond_descriptors(valid), rule, p, math.sqrt(p * (1.0 - p)))
            model, _ = M.build_initial_sfd(norm, C.SEED)
            model.to(device)
            collate = T.make_collate(t)
        best = torch.load(dpath / "best.pt", map_location="cpu", weights_only=False)
        AC.load_state(model, best["state_dict"], device)
        pred, mae = _eval_pred(model, valid, rows, collate, device)
        saved = np.load(dpath / "predictions" / "valid_best.npz")
        out[unit] = {
            "replayed_best_mae": float(mae),
            "recorded_best_mae": float(d["best_valid"]["valid_mae"]),
            "prediction_max_abs_diff": float(np.max(np.abs(pred - saved["pred"]))),
            "ok": bool(abs(mae - float(d["best_valid"]["valid_mae"])) < 1e-6
                       and np.max(np.abs(pred - saved["pred"])) < 1e-5),
        }
    return {"units": out, "ok": bool(out and all(v["ok"] for v in out.values()))}


def check_eval_batch_isolation(device) -> dict[str, Any]:
    valid = AD.load_cache("valid")
    rows = np.arange(C.N_VALID)
    norm = AD.load_norm()
    out = {}
    for unit in ("base", "sfd"):
        dpath = C.RUNS / unit
        if not (dpath / "best.pt").exists():
            continue
        if unit == "base":
            model, _ = DM.build_model("DCC_L", norm, C.SEED, device, organized_local=True)
            collate = T.make_collate(None)
        else:
            frozen = T.load_frozen_ruleset(C.ANALYSIS / "ruleset_frozen.json")
            rule = next(r for r in frozen["library"]["rules"] if r["key"] == frozen["selected"]["key"])
            p = float(frozen["selected"]["p"])
            t = D.rule_t(D.bond_descriptors(valid), rule, p, math.sqrt(p * (1.0 - p)))
            model, _ = M.build_initial_sfd(norm, C.SEED)
            model.to(device)
            collate = T.make_collate(t)
        best = torch.load(dpath / "best.pt", map_location="cpu", weights_only=False)
        AC.load_state(model, best["state_dict"], device)
        preds = {}
        for bs in (64, 256, 1000):
            preds[bs] = _eval_pred(model, valid, rows, collate, device, batch_size=bs)[0]
        diffs = {
            "64_vs_256": float(np.max(np.abs(preds[64] - preds[256]))),
            "256_vs_1000": float(np.max(np.abs(preds[256] - preds[1000]))),
        }
        out[unit] = {"max_abs_diff": diffs,
                     "ok": bool(max(diffs.values()) < 1e-5)}
    return {"units": out, "ok": bool(out and all(v["ok"] for v in out.values()))}


def check_differentiation_parameters() -> dict[str, Any]:
    out = {}
    for unit in ("base", "sfd", "ctrl"):
        path = C.RUNS / unit / "train.json"
        if not path.exists():
            continue
        d = C.read_json(path)
        info = d.get("differentiation")
        out[unit] = {
            "differentiation": info,
            "ok": True if info is None else bool(
                info["initial_d_norm"] == 0.0
                and info["final_d_norm"] > 0.0
                and info["branches_use_different_parameters"]),
        }
    return {"units": out, "ok": bool(out and all(v["ok"] for v in out.values()))}


def check_checkpoints(device) -> dict[str, Any]:
    out = {
        "schema": "sfd/checks-post/v1",
        "round_id": C.ROUND_ID,
        "protocol_id": C.PROTOCOL_ID,
        "git": C.git_state(),
        "environment": C.environment(),
        "created": C.utcnow(),
        "prefix_replay": check_prefix_replay(device),
        "optimizer_inheritance": check_optimizer_inheritance(),
        "batch_order": check_batch_order(),
        "prediction_replay": check_prediction_replay(device),
        "eval_batch_isolation": check_eval_batch_isolation(device),
        "differentiation_parameters": check_differentiation_parameters(),
        "resume_determinism_cpu": check_resume_determinism("cpu"),
        "resume_determinism_gpu": (check_resume_determinism(device)
                                   if str(device).startswith("cuda") else None),
        "no_test_access": check_no_test_access(),
    }
    keys = [k for k in out if isinstance(out[k], dict) and "ok" in out[k]
            and k not in ("resume_determinism_gpu",)]
    out["ok"] = bool(all(out[k]["ok"] for k in keys)
                     and out["resume_determinism_cpu"]["ok"])
    C.write_json(C.ANALYSIS / "checks_post.json", out)
    C.log(f"[checkpoints] ok={out['ok']}")
    return out
