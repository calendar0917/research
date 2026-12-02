"""Minimal correctness checks for the common-readout bottleneck round.

Only the checks the task brief asks for (section 8), nothing more:

1. Train/Valid row identity, labels and scaler;
2. both encoders inherit the historical initial state bit-for-bit;
3. the two common readers start bit-identical;
4. parameter accounting, effective input widths and gradient flow;
5. atom renumbering, edge order and eval-batch isolation invariance;
6. the eval-mode positive control: the common readout family contains the
   original Gx dense head and the original LCRC ``f``/``rho`` readout.

The witness is a *function-class* statement.  Constructed parameters are never
used for a formal training initialisation.
"""

from __future__ import annotations

import itertools
from typing import Any, Mapping, Sequence

import numpy as np

import cbr_common as C
import cbr_data as D
import cbr_models as M
import cbr_train as T


def _torch():
    import torch

    return torch


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _to_device(batch: Mapping[str, Any], device) -> dict[str, Any]:
    return {key: (value.to(device) if hasattr(value, "to") else value) for key, value in batch.items()}


def _predict(model, b, split: str, rows: Sequence[int], device="cpu") -> np.ndarray:
    torch = _torch()
    model.eval()
    with torch.no_grad():
        batch = _to_device(D.collate(b, split, np.asarray(rows, dtype=np.int64)), device)
        return model(batch).detach().cpu().numpy().astype(np.float64).reshape(-1)


def _close(a: np.ndarray, ref: np.ndarray, *, tol: float = 1e-5) -> dict[str, Any]:
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    ref = np.asarray(ref, dtype=np.float64).reshape(-1)
    diff = np.abs(a - ref)
    scale = np.maximum(1.0, np.abs(ref))
    rel = diff / scale
    return {
        "n": int(a.size),
        "max_abs_diff": float(diff.max()) if a.size else 0.0,
        "max_rel_diff": float(rel.max()) if a.size else 0.0,
        "tol": float(tol),
        "pass": bool(a.size == ref.size and (rel <= tol).all()),
    }


# ---------------------------------------------------------------------------
# 1. data identity
# ---------------------------------------------------------------------------


def check_data(b) -> dict[str, Any]:
    mods = D.modules()
    sq_data = mods["sq_data"]
    out: dict[str, Any] = {"check": "data", "dataset": b.dataset}

    # frozen raw files by real file bytes
    out["frozen_files"] = b.frozen_files

    sizes = {split: int(b.global_row_ids[split].size) for split in C.SPLITS}
    out["split_sizes"] = sizes
    out["split_sizes_match"] = sizes == C.EXPECTED_SPLIT_SIZES

    train_ids = np.asarray(b.global_row_ids["train"], dtype=np.int64)
    valid_ids = np.asarray(b.global_row_ids["valid"], dtype=np.int64)
    out["row_ids_unique"] = {
        "train": int(np.unique(train_ids).size) == train_ids.size,
        "valid": int(np.unique(valid_ids).size) == valid_ids.size,
    }
    out["train_valid_disjoint"] = bool(np.intersect1d(train_ids, valid_ids).size == 0)
    out["row_ids_in_range"] = bool(
        train_ids.min() >= 0 and valid_ids.min() >= 0
        and max(train_ids.max(), valid_ids.max()) < int(np.asarray(b.payload["labels"]).size)
    )

    labels = np.asarray(b.payload["labels"], dtype=np.float64)
    target_identity = {}
    for split in C.SPLITS:
        expected = labels[np.asarray(b.global_row_ids[split], dtype=np.int64)]
        target_identity[split] = {
            "max_abs_diff": float(np.max(np.abs(expected - b.targets_raw[split]))),
            "pass": bool(np.array_equal(expected, b.targets_raw[split])),
        }
    out["target_identity"] = target_identity

    train_targets = labels[train_ids]
    expected_scaler = {"mean": float(train_targets.mean()), "std": float(train_targets.std(ddof=0))}
    out["scaler"] = {
        "stored": {k: b.scaler[k] for k in ("mean", "std", "n", "fit_split")},
        "expected_train_only": expected_scaler,
        "max_abs_diff": float(max(abs(b.scaler["mean"] - expected_scaler["mean"]),
                                  abs(b.scaler["std"] - expected_scaler["std"]))),
        "pass": bool(b.scaler["fit_split"] == "train" and b.scaler["n"] == int(train_ids.size)
                     and np.allclose([b.scaler["mean"], b.scaler["std"]],
                                     [expected_scaler["mean"], expected_scaler["std"]], rtol=0, atol=0)),
    }
    out["norm_fingerprint"] = b.extra["norm_fingerprint"]
    out["norm_fingerprint_matches_history"] = (
        b.extra["norm_fingerprint"] == "3c87249a325b1a59cba819d49dfca10df5004690efa7cc2ee22945aa548db4da"
    )
    out["feature_spec_hash"] = b.extra["spec_hash"]
    out["feature_spec_hash_matches_history"] = (
        b.extra["spec_hash"] == "a65c67f9595d9190e7c913d2594ba984a07b51300d63916de865dccca434206c"
    )
    out["scaler_matches_history"] = bool(
        abs(b.scaler["mean"] - 2.1621607144740187) < 1e-12 and abs(b.scaler["std"] - 1.211539840098397) < 1e-12
    )

    # atom order shared between the LCRC cache and the official raw graph cache
    gv = D.gine_view(b.dataset)
    order_mismatch = []
    for split in C.SPLITS:
        atom_ptr = np.asarray(b.caches[split]["atom_ptr"], dtype=np.int64)
        bond_ptr = np.asarray(b.caches[split]["bond_ptr"], dtype=np.int64)
        cache_scal = np.asarray(b.caches[split]["atom_scalar"])
        names = [f.name for f in b.spec.atom_scalar_fields]
        col = names.index("log1p_degree")
        for local, gid in enumerate(np.asarray(b.global_row_ids[split], dtype=np.int64).tolist()):
            lo, hi = int(atom_ptr[local]), int(atom_ptr[local + 1])
            a0, a1 = int(gv.node_ptr[gid]), int(gv.node_ptr[gid + 1])
            if hi - lo != a1 - a0:
                order_mismatch.append({"split": split, "row": int(gid), "reason": "atom_count"})
                break
            deg = np.rint(np.expm1(cache_scal[lo:hi, col].astype(np.float64)))
            if not np.array_equal(deg, gv.degree[a0:a1].astype(np.float64)):
                order_mismatch.append({"split": split, "row": int(gid), "reason": "degree_order"})
                break
            b0, b1 = int(bond_ptr[local]), int(bond_ptr[local + 1])
            idx = np.asarray(b.caches[split]["bond_index"], dtype=np.int64)[b0:b1]
            g0, g1 = int(gv.bond_ptr[gid]), int(gv.bond_ptr[gid + 1])
            if not (np.array_equal(idx[:, 0], gv.bond_u[g0:g1]) and np.array_equal(idx[:, 1], gv.bond_v[g0:g1])):
                order_mismatch.append({"split": split, "row": int(gid), "reason": "bond_order"})
                break
    out["atom_order_shared"] = {"mismatch": order_mismatch, "pass": not order_mismatch}

    # the restricted GINE tensors are the historical ones
    GC = __import__("gr_common")
    import gr_data

    rows = np.arange(0, 8, dtype=np.int64)
    hist = gr_data.GineCache(b.payload, {"train": b.global_row_ids["train"], "valid": b.global_row_ids["valid"],
                                         "test": np.zeros(0, np.int64)})
    tensor_match = {}
    for split in C.SPLITS:
        mine = D.gine_view(b.dataset).batch(split, rows)
        theirs = hist.batch(split, rows)
        bad = [key for key in mine if key in theirs and not _torch().equal(mine[key].cpu(), theirs[key].cpu())]
        tensor_match[split] = {"mismatched_keys": bad, "pass": not bad}
    out["gine_tensors_match_historical"] = tensor_match

    passed = bool(
        out["split_sizes_match"] and all(out["row_ids_unique"].values()) and out["train_valid_disjoint"]
        and out["row_ids_in_range"] and all(v["pass"] for v in target_identity.values())
        and out["scaler"]["pass"] and out["norm_fingerprint_matches_history"]
        and out["feature_spec_hash_matches_history"] and out["scaler_matches_history"]
        and out["atom_order_shared"]["pass"] and all(v["pass"] for v in tensor_match.values())
    )
    out["pass"] = passed
    return out


# ---------------------------------------------------------------------------
# 2/3. inherited encoders and the shared reader
# ---------------------------------------------------------------------------


HIST_INIT = {
    "c1": "7da553949f0b5f9b284ea6b209aca9c19027f8197cd5b670d3dc0650a9770f6b",
    "g0": "a5882e1c1436a5905099921f924cfbe54a985b7240d3781d718cb552ead96486",
    "gx": "34f24eefa00e11d5c0a1cfcd3d5ca836c8b6389a6ccc4cdf0becd33ee4529aaa",
}


def check_models(b, arms: Mapping[str, M.CommonArm]) -> dict[str, Any]:
    torch = _torch()
    out: dict[str, Any] = {"check": "models", "dataset": b.dataset}

    c1_state = M.c1_canonical_state(b.spec, b.norm)
    counts = M.historical_category_counts(b.payload)
    gx_states = M.historical_gx_state(b.spec, b.norm, counts)
    out["historical_init_hashes"] = {
        "c1": C.sha256_state(c1_state),
        "g0": C.sha256_state(gx_states["g0"]),
        "gx": C.sha256_state(gx_states["gx"]),
    }
    out["historical_init_matches"] = {k: out["historical_init_hashes"][k] == v for k, v in HIST_INIT.items()}

    # encoder inheritance, tensor by tensor
    l_enc = M.encoder_state(arms["L-COMMON"])
    c1_trunk = {k: v for k, v in c1_state.items()
                if k.startswith(("atom_encoder.", "bond_encoder.", "local."))
                or k in ("global_mean", "global_scale", "scalar_mean", "scalar_scale")}
    l_diff = [k for k in c1_trunk if k not in l_enc or not torch.equal(l_enc[k], c1_trunk[k])]
    gx_enc = M.encoder_state(arms["GX-COMMON"])
    gx_trunk = {k[len("trunk."):]: v for k, v in gx_states["gx"].items() if k.startswith("trunk.")}
    gx_diff = [k for k in gx_trunk if k not in gx_enc or not torch.equal(gx_enc[k], gx_trunk[k])]
    out["encoder_inheritance"] = {
        "L-COMMON": {"n_keys": len(c1_trunk), "mismatched": l_diff, "pass": not l_diff},
        "GX-COMMON": {"n_keys": len(gx_trunk), "mismatched": gx_diff, "pass": not gx_diff},
    }

    # the two readers are bit-identical
    l_reader = M.reader_state(arms["L-COMMON"])
    gx_reader = M.reader_state(arms["GX-COMMON"])
    reader_diff = [k for k in l_reader if k not in gx_reader or not torch.equal(l_reader[k], gx_reader[k])]
    out["reader_identity"] = {
        "L_sha256": C.sha256_state(l_reader),
        "GX_sha256": C.sha256_state(gx_reader),
        "mismatched": reader_diff,
        "pass": not reader_diff and C.sha256_state(l_reader) == C.sha256_state(gx_reader),
    }
    out["reader_initialised_from_seed"] = C.INIT_SEED_READER

    # parameter accounting and effective input widths
    counts_report = {}
    for name, model in arms.items():
        report = M.parameter_report(model)
        expected_total = C.TOTAL_PARAMS_REFERENCE[name]
        counts_report[name] = {
            **{k: report[k] for k in ("n_parameters", "encoder_params", "reader_params")},
            "expected": {
                "encoder": C.ENCODER_PARAMS[name],
                "reader": C.READER_PARAMS,
                "total": expected_total,
            },
            "pass": bool(report["encoder_params"] == C.ENCODER_PARAMS[name]
                         and report["reader_params"] == C.READER_PARAMS
                         and report["n_parameters"] == expected_total),
        }
    out["parameter_counts"] = counts_report

    rows = np.arange(0, 4, dtype=np.int64)
    batch = _to_device(D.collate(b, "valid", rows), "cpu")
    arms["L-COMMON"].eval()
    arms["GX-COMMON"].eval()
    with torch.no_grad():
        h_l = arms["L-COMMON"].encode(batch)
        h_gx = arms["GX-COMMON"].encode(batch)
        l_pad = h_l[:, C.L_WIDTH:]
        out["effective_input_width"] = {
            "L-COMMON": int(h_l.shape[1]),
            "GX-COMMON": int(h_gx.shape[1]),
            "L_padding_exact_zeros": bool((l_pad == 0).all().item()),
            "L_padding_width": int(l_pad.shape[1]),
            "pass": bool(h_l.shape[1] == C.COMMON_WIDTH and h_gx.shape[1] == C.COMMON_WIDTH
                         and (l_pad == 0).all().item()),
        }
        parts_l = arms["L-COMMON"].parts(batch)
        parts_gx = arms["GX-COMMON"].parts(batch)
        out["z_dimension"] = {"L-COMMON": int(parts_l["z"].shape[1]),
                              "GX-COMMON": int(parts_gx["z"].shape[1]),
                              "expected": C.Z_DIM,
                              "pass": bool(parts_l["z"].shape[1] == C.Z_DIM and parts_gx["z"].shape[1] == C.Z_DIM)}
        n_col = batch["gine_n_atoms"].to(torch.float32)
        out["z_blocks"] = {
            "n_column_matches_atom_counts": bool(torch.equal(parts_l["z"][:, C.Z_DIM - 2], n_col)),
            "log1p_n_column_matches": bool(torch.allclose(parts_l["z"][:, C.Z_DIM - 1], torch.log1p(n_col),
                                                          rtol=0, atol=0)),
            "same_for_both_arms": bool(torch.equal(parts_l["z"][:, -2:], parts_gx["z"][:, -2:])),
        }
        gz_l = arms["L-COMMON"].reader.z_global(batch)
        gz_gx = arms["GX-COMMON"].reader.z_global(batch)
        out["global42_identical"] = {
            "max_abs_diff": float((gz_l - gz_gx).abs().max().item()),
            "reader_buffers_match_norm": bool(
                torch.equal(arms["L-COMMON"].reader.global_mean, arms["GX-COMMON"].reader.global_mean)
                and torch.allclose(arms["L-COMMON"].reader.global_mean,
                                   torch.as_tensor(b.norm["global_mean"], dtype=torch.float32), rtol=0, atol=0)
                and torch.allclose(arms["L-COMMON"].reader.global_scale,
                                   torch.as_tensor(b.norm["global_scale"], dtype=torch.float32), rtol=0, atol=0)
            ),
            "encoder_buffers_match": bool(
                torch.equal(arms["L-COMMON"].encoder.global_scale, arms["GX-COMMON"].encoder.global_scale)
                and torch.equal(arms["L-COMMON"].encoder.global_mean, arms["GX-COMMON"].encoder.global_mean)
            ),
        }

    # gradient flow through both halves of each arm
    grad = {}
    for name, model in arms.items():
        model.train()
        model.zero_grad(set_to_none=True)
        chunk = np.arange(0, C.BATCH_SIZE, dtype=np.int64)
        train_batch = _to_device(D.collate(b, "train", chunk), "cpu")
        T._attach_target(train_batch, chunk, b.y_std["train"], "cpu")
        pred = model(train_batch)
        loss = torch.nn.functional.mse_loss(pred, train_batch["y"].view(-1))
        loss.backward()
        enc = [p for n, p in model.named_parameters() if n.startswith("encoder.")]
        rd = [p for n, p in model.named_parameters() if n.startswith("reader.")]
        enc_grads = [p.grad for p in enc if p.grad is not None]
        rd_grads = [p.grad for p in rd if p.grad is not None]
        grad[name] = {
            "loss": float(loss.item()),
            "encoder_params": len(enc),
            "encoder_with_grad": len(enc_grads),
            "reader_params": len(rd),
            "reader_with_grad": len(rd_grads),
            "encoder_grad_norm": float(torch.sqrt(sum((g.double() ** 2).sum() for g in enc_grads)).item()),
            "reader_grad_norm": float(torch.sqrt(sum((g.double() ** 2).sum() for g in rd_grads)).item()),
            "all_finite": bool(all(torch.isfinite(g).all().item() for g in enc_grads + rd_grads)),
        }
        grad[name]["pass"] = bool(
            len(enc_grads) == len(enc) and len(rd_grads) == len(rd)
            and grad[name]["encoder_grad_norm"] > 0 and grad[name]["reader_grad_norm"] > 0
            and grad[name]["all_finite"]
        )
        model.zero_grad(set_to_none=True)
        model.eval()
    out["gradient_flow"] = grad

    out["pass"] = bool(
        all(out["historical_init_matches"].values())
        and all(v["pass"] for v in out["encoder_inheritance"].values())
        and out["reader_identity"]["pass"]
        and all(v["pass"] for v in counts_report.values())
        and out["effective_input_width"]["pass"]
        and out["z_dimension"]["pass"]
        and out["z_blocks"]["n_column_matches_atom_counts"]
        and out["z_blocks"]["log1p_n_column_matches"]
        and out["z_blocks"]["same_for_both_arms"]
        and out["global42_identical"]["reader_buffers_match_norm"]
        and out["global42_identical"]["encoder_buffers_match"]
        and out["global42_identical"]["max_abs_diff"] == 0.0
        and all(v["pass"] for v in grad.values())
    )
    return out


# ---------------------------------------------------------------------------
# 5. invariances
# ---------------------------------------------------------------------------


def _raw_row(b, split: str, local_row: int) -> tuple[dict[str, Any], int]:
    gid = int(np.asarray(b.global_row_ids[split], dtype=np.int64)[local_row])
    return D.modules()["sq_data"].lipo_raw_row(b.lipo_raw, gid), gid


def _rebuild_batch(b, raw_row: Mapping[str, Any], row_index: int):
    mods = D.modules()
    graph = mods["adapters"].lipo_row_to_graph(raw_row, int(row_index), b.spec)
    cache = mods["lcrc_data"].build_cache([graph], b.spec, split="permuted")
    batch = b.collate(cache, np.asarray([0], dtype=np.int64))
    batch["n_graphs"] = 1
    return batch


def readout_isolation(b, arms: Mapping[str, M.CommonArm]) -> dict[str, Any]:
    """The new readout must not care how molecules are grouped into batches."""
    torch = _torch()
    order = T.split_targets(b, "valid")[0][:32]
    out: dict[str, Any] = {}
    for name, model in arms.items():
        model.eval()
        per_graph: list[torch.Tensor] = []
        with torch.no_grad():
            for row in order.tolist():
                batch = D.collate(b, "valid", np.asarray([int(row)], dtype=np.int64))
                per_graph.append(model.encode(batch))
            h_all = torch.cat(per_graph, dim=0)
            counts = torch.as_tensor([h.shape[0] for h in per_graph], dtype=torch.long)
            atom_batch = torch.repeat_interleave(torch.arange(counts.numel(), dtype=torch.long), counts)
            full_batch = D.collate(b, "valid", order)
            z_all = model.reader.z_global(full_batch)
            chunked = []
            offset = 0
            for h in per_graph:
                n = int(h.shape[0])
                chunked.append(model.reader.parts(h, torch.zeros(n, dtype=torch.long), 1,
                                                   {"global": full_batch["global"][len(chunked):len(chunked) + 1]})["pred_std"])
                offset += n
            batched = model.reader.parts(h_all, atom_batch, int(counts.numel()), full_batch)["pred_std"]
        out[name] = _close(torch.cat(chunked).numpy(), batched.detach().numpy())
        out[name]["pass"] = bool(out[name]["pass"])
    return {"check": "readout_batch_isolation", **out, "pass": all(v["pass"] for v in out.values())}


def edge_feature_alignment(b, chunk_size: int, split: str = "valid") -> dict[str, Any]:
    """Fraction of directed edges that receive a *foreign* molecule's bond features.

    The inherited ``GineTrunk.encode_edges`` builds the directed edge features as
    ``cat([bond_feat, bond_feat])`` while the message graph stores each graph's
    edges as ``[u->v block, v->u block]``.  With one graph per batch that is
    exact; with several graphs the second block picks up other molecules' bonds.
    This is a property of the frozen historical encoder, not of this round.
    """
    order = T.split_targets(b, split)[0]
    total = 0
    mismatched = 0
    per_chunk: list[dict[str, Any]] = []
    for start in range(0, order.size, int(chunk_size)):
        batch = D.collate(b, split, order[start:start + int(chunk_size)])
        counts = batch["bond_counts"].numpy()
        n_bonds = int(counts.sum())
        bond_graph = np.repeat(np.arange(counts.size), counts)
        edge_graph = np.repeat(np.arange(counts.size), 2 * counts)
        assigned = bond_graph[np.arange(2 * n_bonds) % max(1, n_bonds)]
        bad = int((assigned != edge_graph).sum())
        total += int(2 * n_bonds)
        mismatched += bad
        per_chunk.append({"n_graphs": int(counts.size), "n_directed_edges": int(2 * n_bonds),
                          "foreign_edge_fraction": float(bad / max(1, 2 * n_bonds))})
    return {
        "split": split,
        "chunk_size": int(chunk_size),
        "n_directed_edges": total,
        "n_foreign_edge_features": mismatched,
        "foreign_edge_fraction": float(mismatched / max(1, total)),
        "per_chunk_head": per_chunk[:3],
        "note": ("exact only for single-molecule batches; inherited identical in the historical "
                 "Gx-native reference and in GX-COMMON (same collate, same eval chunks of 256)"),
    }


def check_invariance(b, arms: Mapping[str, M.CommonArm]) -> dict[str, Any]:
    torch = _torch()
    out: dict[str, Any] = {"check": "invariance", "dataset": b.dataset}
    rng = np.random.default_rng(20261202)
    rows = np.array([0, 1, 2, 3], dtype=np.int64)

    # (a) eval batch isolation: full Valid vs chunk 7 vs one molecule at a time.
    # The inherited Gx edge-feature assembly is batch-composition dependent (see
    # ``edge_feature_alignment``), so this arm is expected to differ here; the
    # *new readout* is isolated separately below.
    isolation = {}
    for name, model in arms.items():
        model.eval()
        full = T.evaluate(model, b, "valid", "cpu")["pred_std"]
        order = T.split_targets(b, "valid")[0]
        chunks_: list[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, order.size, 7):
                batch = _to_device(D.collate(b, "valid", order[start:start + 7]), "cpu")
                chunks_.append(model(batch).detach().cpu().numpy().astype(np.float64))
        chunk7 = np.concatenate(chunks_)
        head = order[:16]
        mixed = _predict(model, b, "valid", head)
        solo = np.array([
            float(_predict(model, b, "valid", np.asarray([int(r)]))[0]) for r in head.tolist()
        ], dtype=np.float64)
        isolation[name] = {
            "chunk7": _close(chunk7, full),
            "batch16_vs_full16": _close(mixed, full[:16]),
            "solo_vs_mixed": _close(solo, mixed),
        }
        isolation[name]["pass"] = bool(isolation[name]["chunk7"]["pass"]
                                      and isolation[name]["batch16_vs_full16"]["pass"]
                                      and isolation[name]["solo_vs_mixed"]["pass"])
        isolation[name]["inherited_batch_dependence"] = bool(name == "GX-COMMON")
    out["eval_batch_isolation"] = isolation
    out["readout_batch_isolation"] = readout_isolation(b, arms)
    out["edge_feature_alignment"] = {
        "chunk_256": edge_feature_alignment(b, 256),
        "chunk_1": edge_feature_alignment(b, 1),
    }

    # (b) atom renumbering (LCRC: full raw -> cache rebuild; Gx: tensor permutation)
    renumber = {}
    for name, model in arms.items():
        model.eval()
        entries = []
        for local_row in rows[:3].tolist():
            raw, gid = _raw_row(b, "valid", local_row)
            base = float(_predict(model, b, "valid", np.asarray([local_row]))[0])
            if name == "L-COMMON":
                atom_class = np.asarray(raw["atom_class"]).reshape(-1)
                perm = rng.permutation(atom_class.size)
                inv = np.argsort(perm)
                new_raw = dict(raw)
                for key in ("atom_class", "atom_charge", "atom_h"):
                    new_raw[key] = np.asarray(raw[key])[perm]
                new_raw["edge_index"] = np.stack([inv[np.asarray(raw["edge_index"][0])],
                                                  inv[np.asarray(raw["edge_index"][1])]])
                batch = _rebuild_batch(b, new_raw, local_row)
            else:
                batch = _permute_nodes(D.collate(b, "valid", np.asarray([local_row], dtype=np.int64)), rng)
            with torch.no_grad():
                pred = float(model(_to_device(batch, "cpu")).detach().numpy().reshape(-1)[0])
            entries.append({"local_row": int(local_row), "global_row_id": int(gid),
                            "base": base, "permuted": pred, "abs_diff": abs(base - pred)})
        ok = all(e["abs_diff"] <= 1e-4 * max(1.0, abs(e["base"])) for e in entries)
        renumber[name] = {"entries": entries, "pass": bool(ok),
                          "method": "raw->cache rebuild" if name == "L-COMMON" else "tensor permutation"}
    out["atom_renumbering"] = renumber

    # (c) edge order (physical bond permutation)
    edge = {}
    for name, model in arms.items():
        model.eval()
        entries = []
        for local_row in rows[:3].tolist():
            raw, gid = _raw_row(b, "valid", local_row)
            base = float(_predict(model, b, "valid", np.asarray([local_row]))[0])
            n_edges = int(np.asarray(raw["edge_index"]).shape[1])
            pairs = n_edges // 2
            perm = rng.permutation(pairs)
            if name == "L-COMMON":
                columns = rng.permutation(n_edges)
                new_raw = dict(raw)
                new_raw["edge_index"] = np.asarray(raw["edge_index"])[:, columns]
                for key in ("edge_class", "edge_stereo"):
                    new_raw[key] = np.asarray(raw[key])[columns]
                batch = _rebuild_batch(b, new_raw, local_row)
            else:
                batch = _permute_bonds(D.collate(b, "valid", np.asarray([local_row], dtype=np.int64)), perm)
            with torch.no_grad():
                pred = float(model(_to_device(batch, "cpu")).detach().numpy().reshape(-1)[0])
            entries.append({"local_row": int(local_row), "global_row_id": int(gid),
                            "base": base, "permuted": pred, "abs_diff": abs(base - pred)})
        ok = all(e["abs_diff"] <= 1e-4 * max(1.0, abs(e["base"])) for e in entries)
        edge[name] = {"entries": entries, "pass": bool(ok)}
    out["edge_order"] = edge

    out["pass"] = bool(
        isolation["L-COMMON"]["pass"]
        and out["readout_batch_isolation"]["pass"]
        and all(v["pass"] for v in renumber.values())
        and all(v["pass"] for v in edge.values())
        and out["edge_feature_alignment"]["chunk_1"]["foreign_edge_fraction"] == 0.0
    )
    out["inherited_noninvariance"] = {
        "GX-COMMON": {
            "source": "frozen historical GineTrunk.encode_edges (cat([bond_feat, bond_feat]) vs per-graph blocks)",
            "present_in_historical_Gx_native": True,
            "chunk_256_foreign_edge_fraction": out["edge_feature_alignment"]["chunk_256"]["foreign_edge_fraction"],
            "max_abs_pred_diff_full_vs_chunk7": isolation["GX-COMMON"]["chunk7"]["max_abs_diff"],
            "note": ("L-COMMON is exactly invariant; the new common readout is exactly invariant given h "
                     "(readout_batch_isolation). Only the inherited Gx encoder carries this property, "
                     "identically in history and in this round, so the Gx readout comparison is unaffected."),
        }
    }
    return out


def _permute_nodes(batch: Mapping[str, Any], rng) -> dict[str, Any]:
    torch = _torch()
    n_atoms = int(batch["atom_batch"].numel())
    perm = torch.as_tensor(rng.permutation(n_atoms), dtype=torch.long)
    inv = torch.empty_like(perm)
    inv[perm] = torch.arange(n_atoms, dtype=torch.long)
    out = dict(batch)
    for key in ("atom_feat", "atom_scalar", "degree", "min_ring", "x_cat", "deg", "ring", "atom_batch"):
        if key in out:
            out[key] = out[key][perm]
    out["edge_index"] = inv[out["edge_index"]]
    if "bond_index" in out and out["bond_index"].numel():
        out["bond_index"] = inv[out["bond_index"]]
    return out


def _permute_bonds(batch: Mapping[str, Any], perm: np.ndarray) -> dict[str, Any]:
    torch = _torch()
    out = dict(batch)
    perm_t = torch.as_tensor(np.asarray(perm), dtype=torch.long)
    pairs = int(perm_t.numel())
    # one graph: columns [0, B) are u->v, [B, 2B) are v->u
    blocks = torch.cat([perm_t, perm_t + pairs])
    if "edge_index" in out and out["edge_index"].shape[1] == 2 * pairs:
        out["edge_index"] = out["edge_index"][:, blocks]
    if "edge_cat" in out and out["edge_cat"].shape[0] == 2 * pairs:
        out["edge_cat"] = out["edge_cat"][blocks]
    if "bond_index" in out and out["bond_index"].numel() == pairs:
        out["bond_index"] = out["bond_index"][perm_t]
    if "bond_feat" in out and out["bond_feat"].shape[0] == pairs:
        out["bond_feat"] = out["bond_feat"][perm_t]
    return out


# ---------------------------------------------------------------------------
# 6. eval-mode positive control (readout family containment)
# ---------------------------------------------------------------------------


def witness_gx(b, arms: Mapping[str, M.CommonArm]) -> dict[str, Any]:
    """A random native ``DenseHead('Gx')`` must be exactly representable."""
    torch = _torch()
    GC, GM = M._gr()
    counts = M.historical_category_counts(b.payload)
    GC.set_global_seeds(20261202)
    native = GM.DenseHead("Gx", C.GLOBAL_DIM).eval()
    w1 = native.net[0].weight.detach().clone()     # (128, 299)
    b1 = native.net[0].bias.detach().clone()       # (128,)
    w2 = native.net[3].weight.detach().clone()     # (1, 128)
    b2 = native.net[3].bias.detach().clone()       # (1,)

    reader = M.CommonReader(b.norm).eval()
    with torch.no_grad():
        for p in reader.parameters():
            p.zero_()
        # q contributes nothing for the Gx native head
        h = C.COMMON_WIDTH
        start_g = 4 * C.COMMON_WIDTH
        reader.predictor[0].weight[:h, 0:h] = w1[:, 0:h]
        reader.predictor[0].weight[:h, h:2 * h] = w1[:, h:2 * h]
        reader.predictor[0].weight[:h, start_g:start_g + C.GLOBAL_DIM] = w1[:, 2 * h:2 * h + C.GLOBAL_DIM]
        reader.predictor[0].weight[:h, C.Z_DIM - 1] = w1[:, 2 * h + C.GLOBAL_DIM]  # log1p n
        reader.predictor[0].bias[:h] = b1
        reader.predictor[3].weight[0, :h] = w2[0]
        reader.predictor[3].bias[0] = b2[0]

    arm = arms["GX-COMMON"]
    state = arm.state_dict()
    state = {**state, **{f"reader.{k}": v for k, v in reader.state_dict().items()}}
    arm.load_state_dict(state, strict=True)
    arm.eval()

    # native reference on the identical encoder + identical head
    ref = GM.DenseGraphModel(arm.encoder, native).eval()
    diffs = []
    for start in range(0, 64, 32):
        rows = np.arange(start, start + 32, dtype=np.int64)
        batch = _to_device(D.collate(b, "valid", rows), "cpu")
        with torch.no_grad():
            pred = arm(batch).detach().numpy().astype(np.float64)
            ref_pred = ref.parts(batch)["pred_std"].detach().numpy().astype(np.float64)
        diffs.append(_close(pred, ref_pred, tol=1e-4))
    worst = max(diffs, key=lambda d: d["max_rel_diff"])
    return {
        "check": "witness_gx_native",
        "hidden_units_needed": int(C.COMMON_WIDTH),
        "hidden_units_available": int(C.PRED_HIDDEN),
        "identity_construction": "s1/m1/global42/log1p_n copied; m2 and sq weights zero; native bias kept",
        **worst,
        "pass": bool(all(d["pass"] for d in diffs)),
    }


def witness_lcrc(b, arms: Mapping[str, M.CommonArm]) -> dict[str, Any]:
    """A random native LCRC ``f``/``rho`` pair must be exactly representable."""
    torch = _torch()
    cr_models = M._rc()
    spec, norm = b.spec, b.norm
    # Any native readout instance works: draw one on a fixed probe stream.
    GC, _ = M._gr()
    GC.set_global_seeds(20261202)
    native = cr_models.ArmA(spec, norm)
    native.load_canonical(M.c1_canonical_state(spec, norm))
    f_lin0, f_lin1 = native.f.lins[0], native.f.lins[1]
    r_lin0, r_lin1 = native.rho.lins[0], native.rho.lins[1]
    w1f = f_lin0.weight.detach().clone()   # (64, 64)
    b1f = f_lin0.bias.detach().clone()     # (64,)
    w2f = f_lin1.weight.detach().clone()   # (1, 64)
    b2f = f_lin1.bias.detach().clone()     # (1,)
    w1r = r_lin0.weight.detach().clone()   # (64, 171)
    b1r = r_lin0.bias.detach().clone()     # (64,)
    w2r = r_lin1.weight.detach().clone()   # (1, 64)
    b2r = r_lin1.bias.detach().clone()     # (1,)

    reader = M.CommonReader(norm).eval()
    with torch.no_grad():
        for p in reader.parameters():
            p.zero_()
        # q: hidden units 0..63 = f's hidden layer on the 64 LCRC dims (upper 64 are exact zeros)
        reader.q.weight[: C.L_WIDTH, : C.L_WIDTH] = w1f
        reader.q.bias[: C.L_WIDTH] = b1f
        # f's output layer: ONE linear functional of sq (64 coeffs) + the n * bias term,
        # realised exactly with the two-unit antisymmetry identity below.
        for j in range(C.L_WIDTH):
            reader.predictor[0].weight[128, 3 * C.COMMON_WIDTH + j] = w2f[0, j]
            reader.predictor[0].weight[129, 3 * C.COMMON_WIDTH + j] = -w2f[0, j]
        reader.predictor[0].weight[128, C.Z_DIM - 2] = b2f[0]
        reader.predictor[0].weight[129, C.Z_DIM - 2] = -b2f[0]
        reader.predictor[3].weight[0, 128] = 1.0
        reader.predictor[3].weight[0, 129] = -1.0
        # rho's 64 hidden units (m1 / m2 / global42 / log1p n)
        g0 = 4 * C.COMMON_WIDTH
        for j in range(C.L_WIDTH):
            unit = C.L_WIDTH + j
            # rho hidden unit j reads ALL 171 inputs: global42 | mean h64 | mean h^2_64 | log1p n
            reader.predictor[0].weight[unit, C.COMMON_WIDTH:C.COMMON_WIDTH + C.L_WIDTH] = \
                w1r[j, C.GLOBAL_DIM:C.GLOBAL_DIM + C.L_WIDTH]
            reader.predictor[0].weight[unit, 2 * C.COMMON_WIDTH:2 * C.COMMON_WIDTH + C.L_WIDTH] = \
                w1r[j, C.GLOBAL_DIM + C.L_WIDTH:C.GLOBAL_DIM + 2 * C.L_WIDTH]
            reader.predictor[0].weight[unit, C.Z_DIM - 1] = w1r[j, C.GLOBAL_DIM + 2 * C.L_WIDTH]
            reader.predictor[0].weight[unit, g0:g0 + C.GLOBAL_DIM] = w1r[j, : C.GLOBAL_DIM]
            reader.predictor[0].bias[unit] = b1r[j]
            reader.predictor[3].weight[0, unit] = w2r[0, j]
        reader.predictor[3].bias[0] = b2r[0]

    arm = arms["L-COMMON"]
    # the witness uses the arm's own encoder, but a fresh native reference on it
    state = arm.state_dict()
    state = {**state, **{f"reader.{k}": v for k, v in reader.state_dict().items()}}
    arm.load_state_dict(state, strict=True)
    arm.eval()
    ref = cr_models.ArmA(spec, norm)
    ref.load_canonical(M.c1_canonical_state(spec, norm))
    ref.trunk = arm.encoder  # identical encoder instance
    ref.eval()

    # identity sanity: SiLU(x) - SiLU(-x) == x
    probe = torch.linspace(-6.0, 6.0, 4001, dtype=torch.float32)
    identity_err = float((torch.nn.functional.silu(probe) - torch.nn.functional.silu(-probe) - probe).abs().max().item())

    diffs = []
    for start in range(0, 64, 32):
        rows = np.arange(start, start + 32, dtype=np.int64)
        batch = _to_device(D.collate(b, "valid", rows), "cpu")
        with torch.no_grad():
            pred = arm(batch).detach().numpy().astype(np.float64)
            ref_pred = ref.parts(batch)["pred_std"].detach().numpy().astype(np.float64)
        diffs.append(_close(pred, ref_pred, tol=1e-4))
    worst = max(diffs, key=lambda d: d["max_rel_diff"])
    n_units = C.L_WIDTH + C.L_WIDTH + 2
    return {
        "check": "witness_lcrc_native",
        "hidden_units_needed": int(n_units),
        "hidden_units_available": int(C.PRED_HIDDEN),
        "native_activation": "SiLU",
        "native_biases_present": True,
        "rho_input_order": ["global42 (42)", "mean h (64)", "mean h^2 (64)", "log1p n (1)"],
        "silu_antisymmetry_max_abs_err": identity_err,
        "identity_construction": (
            "f hidden 0..63 in q; the WHOLE f output functional (w2f . sq + b2f n) in two "
            "+- units (SiLU(x)-SiLU(-x)=x); rho hidden 64..127 on m1/m2/global42/log1p_n; "
            "rho output bias kept"
        ),
        **worst,
        "pass": bool(all(d["pass"] for d in diffs) and identity_err < 1e-5 and n_units <= C.PRED_HIDDEN),
    }


# ---------------------------------------------------------------------------
# driver
# ---------------------------------------------------------------------------


def run_all(b, arms: Mapping[str, M.CommonArm]) -> dict[str, Any]:
    checks = {
        "data": check_data(b),
        "models": check_models(b, arms),
        "invariance": check_invariance(b, arms),
    }
    # the witnesses overwrite the readers -> run them last, and rebuild arms after
    checks["witness_gx"] = witness_gx(b, arms)
    arms = M.build_arms(b)
    checks["witness_lcrc"] = witness_lcrc(b, arms)
    checks["pass"] = bool(all(v["pass"] for v in checks.values() if isinstance(v, dict) and "pass" in v))
    checks["plan"] = T.plan_report(C.EXPECTED_SPLIT_SIZES["train"], C.EPOCHS)
    checks["generated_at"] = C.utcnow()
    checks["git"] = C.git_state()
    checks["environment"] = C.environment()
    checks["schema"] = C.SCHEMA_CHECKS
    checks["test_accessed"] = False
    return checks
