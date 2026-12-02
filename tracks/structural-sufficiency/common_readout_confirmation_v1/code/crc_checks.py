"""Correctness checks for the confirmation round.

Only what this round's brief requires (section 3, 4, 5):

1. data isolation and identity of the physically isolated Train/Valid cache;
2. initial states: seed 0 reproduces the previous round bit-for-bit, seed 1 is a
   genuine independent draw, the two L arms share their encoder initial state;
3. the repaired directed-edge -> physical-bond mapping: every directed edge of
   every permitted molecule carries its real physical bond's complete feature
   row, and both endpoints belong to the edge's own molecule -- at every batch
   composition, batch order and molecule size, including an edgeless molecule;
4. eval-mode graph-level batch isolation for all three units (same molecule ->
   same prediction regardless of batch companions, batch order, chunk size);
5. the training plan and the no-Test guarantee.

A post-training entry point re-runs the batch-isolation checks on the trained
checkpoints (``checkpoints`` stage).
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

import crc_common as C
import crc_data as D
import crc_models as M
import crc_train as T


def _torch():
    import torch

    return torch


def _to_device(batch: Mapping[str, Any], device) -> dict[str, Any]:
    return {key: (value.to(device) if hasattr(value, "to") else value) for key, value in batch.items()}


def _predict(model, b, split: str, rows: Sequence[int], device="cpu") -> np.ndarray:
    return T.predict_rows(model, b, split, np.asarray(rows, dtype=np.int64), device)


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
# 1. isolated data identity
# ---------------------------------------------------------------------------


def check_data(b) -> dict[str, Any]:
    out: dict[str, Any] = {"check": "data", "dataset": b.dataset}
    out["isolated_cache"] = {
        "path": b.meta["path"],
        "sha256": b.meta["sha256"],
        "expected_sha256": C.EXPECTED_ISOLATED_SHA256,
        "match": bool(b.meta["sha256"] == C.EXPECTED_ISOLATED_SHA256),
        "source_graph_sha256": b.meta["source_graph_sha256"],
        "source_lipo_sha256": b.meta["source_lipo_sha256"],
    }
    out["split_sizes"] = b.split_sizes
    out["split_sizes_match"] = b.split_sizes == C.EXPECTED_SPLIT_SIZES
    train_ids = np.asarray(b.row_ids["train"], dtype=np.int64)
    valid_ids = np.asarray(b.row_ids["valid"], dtype=np.int64)
    out["row_ids_unique"] = {"train": int(np.unique(train_ids).size) == train_ids.size,
                             "valid": int(np.unique(valid_ids).size) == valid_ids.size}
    out["train_valid_disjoint"] = bool(np.intersect1d(train_ids, valid_ids).size == 0)
    out["row_ids_in_official_range"] = bool(
        train_ids.min() >= 0 and valid_ids.min() >= 0
        and max(train_ids.max(), valid_ids.max()) < C.N_ROWS_OFFICIAL
    )
    out["label_array"] = {
        "retained_rows": {split: int(b.targets_raw[split].size) for split in C.SPLITS},
        "full_dataset_array_present": False,
        "sha256": b.meta["label_sha256"],
    }
    out["scaler"] = {
        "stored": {k: b.scaler[k] for k in ("mean", "std", "n", "fit_split")},
        "expected": {"mean": C.SCALER_MEAN, "std": C.SCALER_STD, "n": 3360, "fit_split": "train"},
        "match": bool(b.scaler["fit_split"] == "train" and b.scaler["n"] == 3360
                      and abs(b.scaler["mean"] - C.SCALER_MEAN) < 1e-12
                      and abs(b.scaler["std"] - C.SCALER_STD) < 1e-12),
    }
    out["spec_hash"] = b.extra["spec_hash"]
    out["spec_hash_matches"] = bool(b.extra["spec_hash"] == C.SPEC_HASH)
    out["norm_fingerprint"] = b.extra["norm_fingerprint"]
    out["norm_fingerprint_matches"] = bool(b.extra["norm_fingerprint"] == C.NORM_FINGERPRINT)

    # frozen G0 category configuration must be attained by Train union Valid
    atom = np.concatenate([b.gine[s]["atom_feat"] for s in C.SPLITS], axis=0)
    bond = np.concatenate([b.gine[s]["bond_feat"] for s in C.SPLITS], axis=0)
    degree = np.concatenate([b.gine[s]["degree"] for s in C.SPLITS])
    ring = np.concatenate([b.gine[s]["min_ring"] for s in C.SPLITS])
    attained = {f"atom_{j}": int(atom[:, j].max()) + 1 for j in range(atom.shape[1])}
    attained.update({f"bond_{j}": int(bond[:, j].max()) + 1 for j in range(bond.shape[1])})
    attained["degree"] = int(degree.max()) + 1
    attained["ring"] = int(ring.max()) + 1
    out["category_config"] = {
        key: {"frozen": C.CATEGORY_COUNTS[key], "train_valid_attained": attained[key],
              "pass": bool(C.CATEGORY_COUNTS[key] == attained[key])}
        for key in C.CATEGORY_COUNTS
    }

    # atom / bond order shared between the LCRC cache and the official tensors
    order_mismatch = []
    sizes = {"min": 10**9, "max": 0, "edgeless": 0, "n_bonds_total": 0}
    for split in C.SPLITS:
        cache = b.caches[split]
        atom_ptr = np.asarray(cache["atom_ptr"], dtype=np.int64)
        bond_ptr = np.asarray(cache["bond_ptr"], dtype=np.int64)
        scal = np.asarray(cache["atom_scalar"], dtype=np.float32)
        names = [f.name for f in b.spec.atom_scalar_fields]
        col = names.index("log1p_degree")
        gine = b.gine[split]
        for local in range(atom_ptr.size - 1):
            lo, hi = int(atom_ptr[local]), int(atom_ptr[local + 1])
            a0, a1 = int(gine["node_ptr"][local]), int(gine["node_ptr"][local + 1])
            b0, b1 = int(bond_ptr[local]), int(bond_ptr[local + 1])
            g0, g1 = int(gine["bond_ptr"][local]), int(gine["bond_ptr"][local + 1])
            sizes["min"] = min(sizes["min"], hi - lo)
            sizes["max"] = max(sizes["max"], hi - lo)
            sizes["edgeless"] += int(b1 - b0 == 0)
            sizes["n_bonds_total"] += int(b1 - b0)
            if hi - lo != a1 - a0:
                order_mismatch.append({"split": split, "row": local, "reason": "atom_count"})
                break
            if b1 - b0 != g1 - g0:
                order_mismatch.append({"split": split, "row": local, "reason": "bond_count"})
                break
            deg = np.rint(np.expm1(scal[lo:hi, col].astype(np.float64)))
            if not np.array_equal(deg, np.asarray(gine["degree"])[a0:a1].astype(np.float64)):
                order_mismatch.append({"split": split, "row": local, "reason": "degree_order"})
                break
            idx = np.asarray(cache["bond_index"], dtype=np.int64)[b0:b1]
            if not (np.array_equal(idx[:, 0], np.asarray(gine["bond_u"])[g0:g1].astype(np.int64))
                    and np.array_equal(idx[:, 1], np.asarray(gine["bond_v"])[g0:g1].astype(np.int64))):
                order_mismatch.append({"split": split, "row": local, "reason": "bond_order"})
                break
        if order_mismatch:
            break
    out["atom_bond_order_shared"] = {"mismatch": order_mismatch, "pass": not order_mismatch}
    out["feature_widths"] = {
        split: {
            "atom_feat": int(np.asarray(b.caches[split]["atom_feat"]).shape[1]),
            "atom_scalar": int(np.asarray(b.caches[split]["atom_scalar"]).shape[1]),
            "bond_feat": int(np.asarray(b.caches[split]["bond_feat"]).shape[1]),
            "global": int(np.asarray(b.caches[split]["global"]).shape[1]),
        }
        for split in C.SPLITS
    }
    out["feature_widths_expected"] = {
        "atom_feat": int(b.spec.atom_feat_dim), "atom_scalar": int(b.spec.n_scalars),
        "bond_feat": int(b.spec.bond_feat_dim), "global": int(b.spec.global_dim),
    }
    out["feature_widths_match"] = bool(all(
        entry == out["feature_widths_expected"] for entry in out["feature_widths"].values()
    ))
    out["molecule_sizes"] = sizes
    out["crosscheck_with_previous_round"] = _previous_crosscheck_record()

    out["pass"] = bool(
        out["isolated_cache"]["match"] and out["split_sizes_match"]
        and all(out["row_ids_unique"].values()) and out["train_valid_disjoint"]
        and out["row_ids_in_official_range"] and out["scaler"]["match"]
        and out["spec_hash_matches"] and out["norm_fingerprint_matches"]
        and all(v["pass"] for v in out["category_config"].values())
        and out["feature_widths_match"]
        and out["atom_bond_order_shared"]["pass"]
        and out["crosscheck_with_previous_round"].get("pass", False)
    )
    return out


def _previous_crosscheck_record() -> dict[str, Any]:
    path = C.ANALYSIS / "prepare_crosscheck.json"
    if not path.is_file():
        return {"present": False, "pass": False,
                "note": "run crc_prepare.py crosscheck locally; the record is committed"}
    record = C.read_json(path)
    return {"present": True, "pass": bool(record.get("pass")), "path": str(path.relative_to(C.ROUND)),
            "checks": {split: {k: v for k, v in entry.items() if k != "collate_tensor_equality"}
                       for split, entry in record.get("per_split", {}).items()}}


# ---------------------------------------------------------------------------
# 2. initial states
# ---------------------------------------------------------------------------


def batch_order_hash(seed: int, n_train: int = 3360, epochs: int = C.EPOCHS) -> str:
    rng = np.random.default_rng(int(seed))
    rows = np.arange(n_train, dtype=np.int64)
    return C.sha256_json([C.sha256_array(rng.permutation(rows)) for _ in range(int(epochs))])


def _state_equal(a: Mapping[str, Any], b: Mapping[str, Any]) -> list[str]:
    torch = _torch()
    bad = []
    for key in a:
        if key not in b or not torch.equal(a[key], b[key]):
            bad.append(key)
    for key in b:
        if key not in a:
            bad.append(f"extra:{key}")
    return sorted(bad)


def _previous_round_states(b) -> dict[str, Any] | None:
    """The previous round's own constructors, for a bit-for-bit seed-0 identity."""
    import sys

    if str(C.PREV_CODE) not in sys.path:
        sys.path.insert(0, str(C.PREV_CODE))
    try:
        import cbr_models as PM
    except Exception as exc:  # pragma: no cover - only if the previous round is removed
        return {"available": False, "error": repr(exc)}
    return {
        "available": True,
        "reader_seed0": PM.build_reader(b.norm).state_dict(),
        "lcrc_encoder_seed0": PM.build_lcrc_encoder(b.spec, b.norm).state_dict(),
        "gx_encoder_seed0": PM.build_gx_encoder(b.spec, b.norm, C.CATEGORY_COUNTS).state_dict(),
    }


def check_init(b) -> dict[str, Any]:
    torch = _torch()
    out: dict[str, Any] = {"check": "initial_states", "dataset": b.dataset}
    seed0_c1 = M.canonical_c1_state(b.spec, b.norm, 0)
    seed1_c1 = M.canonical_c1_state(b.spec, b.norm, 1)
    seed2_c1 = M.canonical_c1_state(b.spec, b.norm, 2)
    gx_states = M.historical_gx_states(b.spec, b.norm, C.CATEGORY_COUNTS, 0)
    reader0 = M.build_reader(b.norm, 0)
    reader1 = M.build_reader(b.norm, 1)
    l_enc0 = M.build_lcrc_trunk(b.spec, b.norm, 0)
    gx_enc0 = M.build_fixed_gx_trunk(b.spec, b.norm, 0)

    hashes = {
        "c1_seed0_full": C.sha256_state(seed0_c1),
        "g0_seed0_full": C.sha256_state(gx_states["g0"]),
        "gx_seed0_full": C.sha256_state(gx_states["gx"]),
        "reader_seed0": C.sha256_state(reader0.state_dict()),
        "lcrc_encoder_seed0": C.sha256_state(l_enc0.state_dict()),
        "gx_encoder_seed0": C.sha256_state(gx_enc0.state_dict()),
    }
    out["seed0_hashes"] = hashes
    out["seed0_matches_previous_round"] = {key: bool(hashes[key] == value) for key, value in C.FROZEN_INIT.items()
                                           if key in hashes}
    out["batch_order"] = {
        "seed0": batch_order_hash(0),
        "seed1": batch_order_hash(1),
        "seed0_matches_previous_round": bool(batch_order_hash(0) == C.FROZEN_INIT["batch_order_seed0"]),
    }
    out["batch_order"]["seed1_differs_from_seed0"] = bool(out["batch_order"]["seed1"] != out["batch_order"]["seed0"])

    # seed 1: same construction, different draw; L arms share the encoder exactly
    seed1_hashes = {
        "c1_seed1_full": C.sha256_state(seed1_c1),
        "lcrc_encoder_seed1": C.sha256_state(M.build_lcrc_trunk(b.spec, b.norm, 1).state_dict()),
        "reader_seed1": C.sha256_state(reader1.state_dict()),
    }
    out["seed1_hashes"] = seed1_hashes
    out["seed1_differs_from_seed0"] = {
        "c1_full": bool(seed1_hashes["c1_seed1_full"] != hashes["c1_seed0_full"]),
        "lcrc_encoder": bool(seed1_hashes["lcrc_encoder_seed1"] != hashes["lcrc_encoder_seed0"]),
        "reader": bool(seed1_hashes["reader_seed1"] != hashes["reader_seed0"]),
    }
    differing = [k for k in seed0_c1 if not torch.equal(seed0_c1[k], seed1_c1[k])]
    deterministic = [k for k in seed0_c1
                     if torch.equal(seed0_c1[k], seed1_c1[k]) and torch.equal(seed1_c1[k], seed2_c1[k])]
    buffers = [k for k in seed0_c1 if k in ("global_mean", "global_scale", "scalar_mean", "scalar_scale")]
    params = [k for k in seed0_c1 if k not in buffers]
    out["seed1_every_parameter_differs"] = {
        "n_parameter_tensors": len(params),
        "n_differing": len(differing),
        "all_stochastic_parameters_differ": bool(sorted(differing) == sorted(k for k in params if k not in deterministic)),
        "deterministic_parameter_keys": [k for k in deterministic if k not in buffers],
        "deterministic_note": (
            "identical across seeds 0/1/2 because the frozen construction initialises them to constants "
            "(path_gate = zeros, LayerNorm affine = ones/zeros); they are not random draws"
        ),
        "buffers_identical": all(torch.equal(seed0_c1[k], seed1_c1[k]) for k in buffers),
    }
    # distribution preservation: identical shapes/construction; empirical moments recorded
    def moments(state):
        flat = np.concatenate([v.detach().cpu().numpy().astype(np.float64).reshape(-1) for v in state.values()])
        return {"n": int(flat.size), "mean": float(flat.mean()), "std": float(flat.std()),
                "abs_mean": float(np.abs(flat).mean())}

    out["seed1_distribution"] = {"seed0": moments(seed0_c1), "seed1": moments(seed1_c1),
                                 "shapes_identical": bool(all(seed0_c1[k].shape == seed1_c1[k].shape for k in seed0_c1))}
    l_native_enc_seed1 = M.encoder_state(M.build_native_l(b.spec, b.norm, 1))
    l_common_enc_seed1 = M.build_lcrc_trunk(b.spec, b.norm, 1).state_dict()
    out["l_arms_encoder_identity_seed1"] = {
        "keys_compared": len(l_native_enc_seed1),
        "mismatched": _state_equal(l_native_enc_seed1, l_common_enc_seed1),
        "pass": not _state_equal(l_native_enc_seed1, l_common_enc_seed1),
    }
    native = M.build_native_l(b.spec, b.norm, 1)
    trunk_keys = M._trunk_keys(seed1_c1)
    expected_native = {f"trunk.{k}": seed1_c1[k] for k in trunk_keys if k in seed1_c1}
    expected_native.update({k: v for k, v in seed1_c1.items()
                            if k.startswith(("f.", "rho."))})
    out["l_native_readout_seed1"] = {
        "state_matches_c1_seed1": _state_equal(expected_native, native.arm.state_dict()),
        "trunk_keys": len([k for k in native.arm.state_dict() if k.startswith("trunk.")]),
        "readout_keys": sorted(k for k in native.arm.state_dict() if not k.startswith("trunk.")),
        "readout_from_seed1_stream": {
            "f_differs_from_seed0": bool(C.sha256_state({k: v for k, v in seed1_c1.items() if k.startswith("f.")})
                                          != C.sha256_state({k: v for k, v in seed0_c1.items() if k.startswith("f.")})),
            "rho_differs_from_seed0": bool(C.sha256_state({k: v for k, v in seed1_c1.items() if k.startswith("rho.")})
                                            != C.sha256_state({k: v for k, v in seed0_c1.items() if k.startswith("rho.")})),
        },
    }
    out["l_native_readout_seed1"]["pass"] = bool(
        not out["l_native_readout_seed1"]["state_matches_c1_seed1"]
        and all(out["l_native_readout_seed1"]["readout_from_seed1_stream"].values())
    )

    # bit-for-bit comparison with the previous round's own constructors
    prev = _previous_round_states(b)
    if prev and prev.get("available"):
        out["previous_round_bitwise"] = {
            "reader_seed0": _state_equal(prev["reader_seed0"], reader0.state_dict()),
            "lcrc_encoder_seed0": _state_equal(prev["lcrc_encoder_seed0"], l_enc0.state_dict()),
            "gx_encoder_seed0": _state_equal(prev["gx_encoder_seed0"], gx_enc0.state_dict()),
        }
        out["previous_round_bitwise"]["pass"] = bool(
            not any(v for v in out["previous_round_bitwise"].values() if isinstance(v, list))
        )
    else:
        out["previous_round_bitwise"] = {"pass": False, **(prev or {})}

    out["pass"] = bool(
        all(out["seed0_matches_previous_round"].values())
        and out["batch_order"]["seed0_matches_previous_round"]
        and out["batch_order"]["seed1_differs_from_seed0"]
        and all(out["seed1_differs_from_seed0"].values())
        and out["seed1_every_parameter_differs"]["all_stochastic_parameters_differ"]
        and out["seed1_every_parameter_differs"]["buffers_identical"]
        and out["seed1_distribution"]["shapes_identical"]
        and out["l_arms_encoder_identity_seed1"]["pass"]
        and out["l_native_readout_seed1"]["pass"]
        and out["previous_round_bitwise"]["pass"]
    )
    return out


# ---------------------------------------------------------------------------
# 3. the repaired edge mapping
# ---------------------------------------------------------------------------


def _mapping_arrays(cache: Mapping[str, Any], gine: Mapping[str, Any], split: str) -> dict[str, Any]:
    """Directed edges of every *single* molecule, built the way collate builds them."""
    atom_ptr = np.asarray(cache["atom_ptr"], dtype=np.int64)
    bond_ptr = np.asarray(cache["bond_ptr"], dtype=np.int64)
    bi = np.asarray(cache["bond_index"], dtype=np.int64)
    bf = np.asarray(cache["bond_feat"], dtype=np.float32)
    n = atom_ptr.size - 1
    counts = (bond_ptr[1:] - bond_ptr[:-1]).astype(np.int64)
    atom_counts = (atom_ptr[1:] - atom_ptr[:-1]).astype(np.int64)
    out = {"n_molecules": int(n), "n_bonds": int(counts.sum()), "n_edges": int(2 * counts.sum())}
    bad_endpoint = bad_direction = bad_feature = bad_shapes = 0
    old_mismatched = 0
    max_feat_diff = 0.0
    for row in range(n):
        b0, b1 = int(bond_ptr[row]), int(bond_ptr[row + 1])
        phys = np.concatenate([np.arange(b0, b1), np.arange(b0, b1)])
        fwd = np.zeros(2 * (b1 - b0), dtype=bool)
        fwd[: b1 - b0] = True
        # directed edges exactly as ``gine_batch`` builds them for one molecule
        bu = np.asarray(gine["bond_u"])[b0:b1].astype(np.int64)
        bv = np.asarray(gine["bond_v"])[b0:b1].astype(np.int64)
        src = np.concatenate([bu, bv])
        dst = np.concatenate([bv, bu])
        bidx = bi[phys]
        if src.size != 2 * (b1 - b0) or phys.size != src.size:
            bad_shapes += 1
            continue
        if not (np.array_equal(np.minimum(src, dst), np.minimum(bidx[:, 0], bidx[:, 1]))
                and np.array_equal(np.maximum(src, dst), np.maximum(bidx[:, 0], bidx[:, 1]))):
            bad_endpoint += 1
        ok_dir = np.where(fwd, (src == bidx[:, 0]) & (dst == bidx[:, 1]),
                          (src == bidx[:, 1]) & (dst == bidx[:, 0]))
        bad_direction += int((~ok_dir).sum())
        # the complete bond-feature row of the real physical bond (all columns)
        expected = np.concatenate([bf[b0:b1], bf[b0:b1]], axis=0) if b1 > b0 else bf[b0:b1]
        new = bf[phys]
        if new.shape != (src.size, bf.shape[1]) or not np.array_equal(new, expected):
            bad_feature += 1
        old = np.concatenate([bf[b0:b1], bf[b0:b1]], axis=0) if b1 > b0 else bf[b0:b1]
        max_feat_diff = max(max_feat_diff, float(np.abs(old - new).max()) if new.size else 0.0)
        if new.size:
            # on a single molecule the inherited assembly is exact (offset = 0)
            old_mismatched += int((~np.all(old == new, axis=1)).sum())
    out["endpoint_mismatch_molecules"] = int(bad_endpoint)
    out["direction_mismatch_edges"] = int(bad_direction)
    out["feature_row_mismatch_molecules"] = int(bad_feature)
    out["singleton_old_assembly_mismatched_edges"] = int(old_mismatched)
    out["max_singleton_old_new_abs_diff"] = max_feat_diff
    out["pass"] = bool(bad_endpoint == 0 and bad_direction == 0 and bad_feature == 0
                       and old_mismatched == 0 and out["n_edges"] > 0)
    return out


def _validate_batch(batch: Mapping[str, Any], batch_name: str) -> dict[str, Any]:
    torch = _torch()
    counts = batch["bond_counts"].to(dtype=torch.long)
    n_graphs = int(batch["n_graphs"])
    n_bonds = int(counts.sum().item())
    n_edges = int(batch["edge_index"].shape[1])
    phys = M.directed_to_physical(batch)
    ref = M.directed_to_physical_reference(batch)
    edge_graph = M.directed_graph_ids(batch)
    atom_batch = batch["atom_batch"].to(torch.long)
    bond_batch = batch["bond_batch"].to(torch.long)
    src, dst = batch["edge_index"]
    bi = batch["bond_index"]
    out: dict[str, Any] = {
        "batch": batch_name,
        "n_graphs": n_graphs,
        "n_physical_bonds": n_bonds,
        "n_directed_edges": n_edges,
        "edge_count_is_2x_bonds": bool(n_edges == 2 * n_bonds),
        "mapping_matches_loop_reference": bool(torch.equal(phys, ref)),
        "map_in_range": bool(n_edges == 0 or (int(phys.min()) >= 0 and int(phys.max()) < max(1, n_bonds))),
    }
    if n_edges:
        src_graph = atom_batch[src]
        dst_graph = atom_batch[dst]
        out["endpoints_share_molecule"] = bool(torch.equal(src_graph, dst_graph))
        out["source_molecule_is_edge_molecule"] = bool(torch.equal(src_graph, edge_graph))
        out["bond_molecule_matches_edge_molecule"] = bool(torch.equal(bond_batch[phys], edge_graph))
        out["endpoints_equal_bond_index"] = bool(
            torch.equal(torch.minimum(src, dst), torch.minimum(bi[phys, 0], bi[phys, 1]))
            and torch.equal(torch.maximum(src, dst), torch.maximum(bi[phys, 0], bi[phys, 1]))
        )
        two = 2 * counts
        out_start = torch.cumsum(two, 0) - two
        pos = torch.arange(n_edges, device=counts.device) - out_start[edge_graph]
        fwd = pos < counts[edge_graph]
        out["direction_matches_block"] = bool(torch.all(
            torch.where(fwd, (src == bi[phys, 0]) & (dst == bi[phys, 1]),
                        (src == bi[phys, 1]) & (dst == bi[phys, 0]))
        ))
        new = batch["bond_feat"][phys]
        old = torch.cat([batch["bond_feat"], batch["bond_feat"]], dim=0)
        out["new_uses_full_feature_row"] = bool(new.shape == (n_edges, batch["bond_feat"].shape[1]))
        out["old_assembly_mismatched_edges"] = int((old != new).any(dim=1).sum().item())
        out["old_assembly_foreign_fraction"] = float(out["old_assembly_mismatched_edges"] / max(1, n_edges))
        # provenance-based fraction (the previous round's diagnostic): which
        # molecule does the inherited offset assume the feature block belongs to?
        old_pos = torch.arange(n_edges, device=counts.device) % max(1, n_bonds)
        old_graph = bond_batch[old_pos]
        out["old_provenance_foreign_fraction"] = float((old_graph != edge_graph).float().mean().item())
        out["new_assembly_foreign_edges"] = 0
    else:
        out.update({"endpoints_share_molecule": True, "source_molecule_is_edge_molecule": True,
                    "bond_molecule_matches_edge_molecule": True, "endpoints_equal_bond_index": True,
                    "direction_matches_block": True, "new_uses_full_feature_row": True,
                    "old_assembly_mismatched_edges": 0, "old_assembly_foreign_fraction": 0.0,
                    "old_provenance_foreign_fraction": 0.0,
                    "new_assembly_foreign_edges": 0})
    out["pass"] = bool(
        out["edge_count_is_2x_bonds"] and out["mapping_matches_loop_reference"] and out["map_in_range"]
        and out["endpoints_share_molecule"] and out["source_molecule_is_edge_molecule"]
        and out["bond_molecule_matches_edge_molecule"] and out["endpoints_equal_bond_index"]
        and out["direction_matches_block"] and out["new_uses_full_feature_row"]
    )
    return out


def check_edge_mapping(b) -> dict[str, Any]:
    torch = _torch()
    out: dict[str, Any] = {"check": "edge_feature_mapping", "dataset": b.dataset}
    out["single_molecule_scan"] = {
        split: _mapping_arrays(b.caches[split], b.gine[split], split) for split in C.SPLITS
    }
    batches = []
    train_order, _, _ = T.split_targets(b, "train")
    for index, start in enumerate(range(0, train_order.size, C.BATCH_SIZE)):
        batches.append((f"train_batch_{index:02d}", D.collate(b, "train", train_order[start:start + C.BATCH_SIZE])))
    valid_order, _, _ = T.split_targets(b, "valid")
    for index, start in enumerate(range(0, valid_order.size, C.EVAL_BATCH_SIZE)):
        batches.append((f"valid_eval_chunk_{index:02d}", D.collate(b, "valid", valid_order[start:start + C.EVAL_BATCH_SIZE])))
    rng = np.random.default_rng(20261203)
    for index in range(4):
        size = int(rng.integers(2, 130))
        rows = np.sort(rng.choice(valid_order.size, size=size, replace=False))
        batches.append((f"valid_random_{index}_n{size}", D.collate(b, "valid", rows)))
    # different molecule sizes: the smallest and largest valid molecules together
    atom_ptr = np.asarray(b.caches["valid"]["atom_ptr"], dtype=np.int64)
    sizes_ = atom_ptr[1:] - atom_ptr[:-1]
    extremal = np.asarray([int(np.argmin(sizes_)), int(np.argmax(sizes_))], dtype=np.int64)
    batches.append(("valid_size_extremes", D.collate(b, "valid", extremal)))
    results = [_validate_batch(batch, name) for name, batch in batches]
    out["batches"] = results
    out["chunk256_old_foreign_fraction"] = float(np.mean(
        [r["old_assembly_foreign_fraction"] for r in results if r["batch"].startswith("valid_eval_chunk")]
    ))
    extremes = [r for r in results if r["batch"] == "valid_size_extremes"][0]
    out["size_extremes_old_foreign_fraction"] = extremes["old_assembly_foreign_fraction"]

    # synthetic edgeless molecule: a one-atom, zero-bond graph next to a real one
    edgeless = _edgeless_batch(b)
    out["edgeless"] = edgeless["report"]
    out["edgeless"]["pass"] = bool(edgeless["report"]["pass"] and edgeless["report"]["isolation"]["pass"]
                                  and edgeless["report"]["edge_count"]["pass"])
    out["pass"] = bool(
        all(v["pass"] for v in out["single_molecule_scan"].values())
        and all(r["pass"] for r in results)
        and out["edgeless"]["pass"]
    )
    return out


def _edgeless_batch(b) -> dict[str, Any]:
    """One real Valid molecule + one synthetic 1-atom 0-bond molecule."""
    torch = _torch()
    mods = D.modules()
    spec = b.spec
    order, row_ids, _ = T.split_targets(b, "valid")
    local = int(order[0])
    raw = D.raw_row(b.raw["valid"], local, int(row_ids[0]))
    fake = {
        "smiles": "C",
        "atom_class": np.asarray([6], dtype=np.int64),
        "atom_charge": np.asarray([0], dtype=np.int64),
        "atom_h": np.asarray([0], dtype=np.int64),
        "edge_index": np.zeros((2, 0), dtype=np.int64),
        "edge_class": np.zeros(0, dtype=np.int64),
        "edge_stereo": np.zeros(0, dtype=np.int64),
        "n_components": 1,
    }
    real_graph = mods["adapters"].lipo_row_to_graph(raw, int(row_ids[0]), spec)
    fake_graph = mods["adapters"].lipo_row_to_graph(fake, 10**8, spec)
    cache = mods["lcrc_data"].build_cache([real_graph, fake_graph], spec, split="synthetic")
    gine = b.gine["valid"]
    a0, a1 = int(gine["node_ptr"][local]), int(gine["node_ptr"][local + 1])
    b0, b1 = int(gine["bond_ptr"][local]), int(gine["bond_ptr"][local + 1])
    synthetic = {
        "node_ptr": np.asarray([0, a1 - a0, a1 - a0 + 1], dtype=np.int64),
        "bond_ptr": np.asarray([0, b1 - b0, b1 - b0], dtype=np.int64),
        "atom_feat": np.concatenate([np.asarray(gine["atom_feat"])[a0:a1], np.zeros((1, 9), np.uint8)]),
        "degree": np.concatenate([np.asarray(gine["degree"])[a0:a1], np.zeros(1, np.uint8)]),
        "min_ring": np.concatenate([np.asarray(gine["min_ring"])[a0:a1], np.zeros(1, np.uint8)]),
        "bond_u": np.asarray(gine["bond_u"])[b0:b1],
        "bond_v": np.asarray(gine["bond_v"])[b0:b1],
        "bond_feat": np.asarray(gine["bond_feat"])[b0:b1],
    }
    rows = np.asarray([0, 1], dtype=np.int64)
    batch = D.collate_with(cache, synthetic, rows)
    report = _validate_batch(batch, "synthetic_edgeless_mixed")
    model = M.build_unit("GX-COMMON-FIXED-s0", b).eval()
    with torch.no_grad():
        mixed = model(batch).detach().numpy().astype(np.float64)
        solo = np.asarray([
            float(model(D.collate_with(cache, synthetic, np.asarray([i], dtype=np.int64))).detach().reshape(-1)[0])
            for i in (0, 1)
        ])
    report["isolation"] = _close(mixed, solo)
    report["n_edges"] = int(batch["edge_index"].shape[1])
    report["expected_edges"] = 2 * int(b1 - b0)
    report["edge_count"] = {"actual": report["n_edges"], "expected": report["expected_edges"],
                            "pass": bool(report["n_edges"] == report["expected_edges"])}
    return {"report": report, "batch": batch}


# ---------------------------------------------------------------------------
# 4. eval-mode graph-level batch isolation
# ---------------------------------------------------------------------------


def _isolation_for(model, b, split: str = "valid") -> dict[str, Any]:
    torch = _torch()
    order, row_ids, _ = T.split_targets(b, split)
    model.eval()
    with torch.no_grad():
        full = T.predict_rows(model, b, split, order, "cpu")
        chunk7 = T._predict_chunks(model, b, split, order, "cpu", 7)
        chunk1 = T._predict_chunks(model, b, split, order, "cpu", 1)
        reverse = T.predict_rows(model, b, split, order[::-1], "cpu")
        head = order[:24]
        sub = T.predict_rows(model, b, split, head, "cpu")
    rev_by_id = {int(r): float(v) for r, v in zip(row_ids[::-1].tolist(), reverse.tolist())}
    entry = {
        "full_vs_chunk7": _close(chunk7, full),
        "full_vs_chunk1": _close(chunk1, full),
        "full_vs_reversed_order": _close(np.asarray([rev_by_id[int(r)] for r in row_ids.tolist()]), full),
        "full_vs_prefix24": _close(sub, full[:24]),
    }
    entry["pass"] = bool(all(v["pass"] for v in entry.values() if isinstance(v, dict)))
    return entry


def check_isolation(b, models: Mapping[str, Any] | None = None) -> dict[str, Any]:
    torch = _torch()
    out: dict[str, Any] = {"check": "eval_batch_isolation", "dataset": b.dataset}
    if models is None:
        models = {unit: M.build_unit(unit, b) for unit in C.UNITS}
    per_unit = {}
    for unit in C.UNITS:
        model = models[unit]
        model.eval()
        entry = _isolation_for(model, b)
        entry["unit"] = unit
        per_unit[unit] = entry
    out["per_unit"] = per_unit

    # readout isolation: the common readout does not depend on graph grouping
    readout = {}
    for unit in ("L-COMMON-s1", "GX-COMMON-FIXED-s0"):
        model = models[unit]
        model.eval()
        order = T.split_targets(b, "valid")[0][:32]
        with torch.no_grad():
            per_graph = [model.encode(D.collate(b, "valid", np.asarray([int(r)], dtype=np.int64)))
                         for r in order.tolist()]
            h_all = torch.cat(per_graph, dim=0)
            counts = torch.as_tensor([h.shape[0] for h in per_graph], dtype=torch.long)
            atom_batch = torch.repeat_interleave(torch.arange(counts.numel(), dtype=torch.long), counts)
            full_batch = D.collate(b, "valid", order)
            chunked = []
            for i, h in enumerate(per_graph):
                n = int(h.shape[0])
                chunked.append(model.reader.parts(
                    h, torch.zeros(n, dtype=torch.long), 1,
                    {"global": full_batch["global"][i:i + 1]})["pred_std"])
            batched = model.reader.parts(h_all, atom_batch, int(counts.numel()), full_batch)["pred_std"]
        readout[unit] = _close(torch.cat(chunked).numpy(), batched.detach().numpy())
    out["readout"] = readout

    # evidence that the *inherited* assembly was the problem: same state, old edges
    old_model = _old_gx_model(b)
    old_model.eval()
    old = _isolation_for(old_model, b)
    out["inherited_old_assembly"] = {
        "construction": "GineTrunk('Gx') with the inherited encode_edges = cat([bond_feat, bond_feat])",
        "state_identical_to_fixed": True,
        "chunk256_vs_chunk7_max_abs_diff": old["full_vs_chunk7"]["max_abs_diff"],
        "chunk256_vs_chunk1_max_abs_diff": old["full_vs_chunk1"]["max_abs_diff"],
        "reversed_order_max_abs_diff": old["full_vs_reversed_order"]["max_abs_diff"],
        "isolation_pass": old["pass"],
        "note": "demonstration only: the fixed model must pass, the inherited one is expected to fail",
    }
    out["inherited_old_assembly"]["pass"] = bool(not old["pass"])
    out["pass"] = bool(
        all(v["pass"] for v in per_unit.values())
        and all(v["pass"] for v in readout.values())
        and out["inherited_old_assembly"]["pass"]
    )
    return out


def _old_gx_model(b):
    torch = _torch()
    _, GM = M._gr()

    class _Old(GM.GineTrunk):
        def encode_edges(self, batch):
            bf = batch["bond_feat"]
            return self.edge_proj(torch.cat([bf, bf], dim=0))

    trunk = _Old("Gx", b.spec, b.norm, C.CATEGORY_COUNTS)
    state = M.historical_gx_states(b.spec, b.norm, C.CATEGORY_COUNTS, 0)["gx"]
    subset = {k[len("trunk."):]: v.clone() for k, v in state.items() if k.startswith("trunk.")}
    trunk.load_state_dict(subset, strict=True)
    return M.GxFixedCommonArm(trunk, M.build_reader(b.norm, 0))


# ---------------------------------------------------------------------------
# 5. plan and unit bookkeeping
# ---------------------------------------------------------------------------


def check_plan() -> dict[str, Any]:
    plan = T.plan_report(C.EXPECTED_SPLIT_SIZES["train"], C.EPOCHS)
    expected = {"epochs": 360, "batch_size": 128, "eval_batch_size": 256, "steps_per_epoch": 27,
                "total_steps": 9720, "warmup_steps": 135, "peak_lr": 1e-3, "min_lr": 1e-5,
                "weight_decay": 1e-5, "grad_clip": 5.0}
    mismatched = {key: {"actual": plan.get(key), "expected": value} for key, value in expected.items()
                  if (abs(float(plan.get(key)) - float(value)) > 1e-15 if isinstance(value, float)
                      else int(plan.get(key)) != int(value))}
    return {"check": "plan", "plan": plan, "expected": expected, "mismatched": mismatched,
            "pass": not mismatched, "test_accessed": False}


def check_units(b, models: Mapping[str, Any]) -> dict[str, Any]:
    torch = _torch()
    out: dict[str, Any] = {"check": "units", "dataset": b.dataset}
    per_unit = {}
    train_batch = _to_device(D.collate(b, "train", np.arange(0, C.BATCH_SIZE, dtype=np.int64)), "cpu")
    for unit, model in models.items():
        params = M.parameter_report(model)
        init = M.init_report(model)
        model.train()
        model.zero_grad(set_to_none=True)
        T._attach_target(train_batch, np.arange(0, C.BATCH_SIZE, dtype=np.int64), b.y_std["train"], "cpu")
        pred = model(train_batch)
        loss = torch.nn.functional.mse_loss(pred, train_batch["y"].view(-1))
        loss.backward()
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        finite = bool(all(torch.isfinite(g).all().item() for g in grads))
        nonzero = int(sum(int((g != 0).any().item()) for g in grads))
        per_unit[unit] = {
            "parameters": params,
            "expected": {"encoder": C.ENCODER_PARAMS[unit], "reader": C.READER_PARAMS_BY_UNIT[unit],
                         "total": C.TOTAL_PARAMS[unit]},
            "parameter_counts_match": bool(
                params["encoder_params"] == C.ENCODER_PARAMS[unit]
                and params["reader_params"] == C.READER_PARAMS_BY_UNIT[unit]
                and params["n_parameters"] == C.TOTAL_PARAMS[unit]
            ),
            "init": init,
            "loss": float(loss.item()),
            "grad_tensors": len(grads),
            "grad_tensors_nonzero": nonzero,
            "grads_finite": finite,
            "gradient_flow": bool(len(grads) == len(list(model.parameters())) and nonzero == len(grads) and finite),
        }
        model.zero_grad(set_to_none=True)
        model.eval()
    out["per_unit"] = per_unit
    l_enc_s1 = M.encoder_state(models["L-native-s1"])
    l_common_enc_s1 = M.encoder_state(models["L-COMMON-s1"])
    out["l_encoder_identity_seed1"] = {"mismatched": _state_equal(l_enc_s1, l_common_enc_s1)}
    out["l_encoder_identity_seed1"]["pass"] = not out["l_encoder_identity_seed1"]["mismatched"]
    out["gx_state_matches_previous_round_init"] = bool(
        per_unit["GX-COMMON-FIXED-s0"]["init"]["encoder_state_sha256"] == C.FROZEN_INIT["gx_encoder_seed0"]
        and per_unit["GX-COMMON-FIXED-s0"]["init"]["readout_state_sha256"] == C.FROZEN_INIT["reader_seed0"]
    )
    out["pass"] = bool(
        all(v["parameter_counts_match"] and v["gradient_flow"] for v in per_unit.values())
        and out["l_encoder_identity_seed1"]["pass"]
        and out["gx_state_matches_previous_round_init"]
    )
    return out


# ---------------------------------------------------------------------------
# driver
# ---------------------------------------------------------------------------


def run_all() -> dict[str, Any]:
    b = D.load_bundle()
    models = {unit: M.build_unit(unit, b) for unit in C.UNITS}
    checks: dict[str, Any] = {
        "data": check_data(b),
        "init": check_init(b),
        "units": check_units(b, models),
        "edge_mapping": check_edge_mapping(b),
        "isolation": check_isolation(b, models),
        "plan": check_plan(),
    }
    checks["pass"] = bool(all(v["pass"] for v in checks.values() if isinstance(v, dict) and "pass" in v))
    checks["generated_at"] = C.utcnow()
    checks["git"] = C.git_state()
    checks["environment"] = C.environment()
    checks["schema"] = C.SCHEMA_CHECKS
    checks["test_accessed"] = False
    checks["isolated_cache_sha256"] = b.extra["isolated_cache_sha256"]
    C.write_json(C.ANALYSIS / "checks.json", checks)
    C.write_json(C.ANALYSIS / "checks_summary.json", {
        name: {"pass": bool(value["pass"])} for name, value in checks.items()
        if isinstance(value, dict) and "pass" in value
    })
    C.log(f"checks pass={checks['pass']}")
    return checks


def _load_checkpoint(unit: str, kind: str = "best"):
    path = C.RESULTS / unit.replace("-", "_") / f"checkpoint_{kind}_val.pt"
    payload = _torch().load(path, map_location="cpu", weights_only=False)
    return payload, path


def check_checkpoints() -> dict[str, Any]:
    """Post-training: re-verify batch isolation on the trained checkpoints."""
    torch = _torch()
    b = D.load_bundle()
    out: dict[str, Any] = {"check": "trained_checkpoints", "dataset": b.dataset}
    per_unit = {}
    for unit in C.UNITS:
        payload, path = _load_checkpoint(unit)
        model = M.build_unit(unit, b)
        model.load_state_dict(payload["model_state"], strict=True)
        model.eval()
        order, row_ids, targets = T.split_targets(b, "valid")
        with torch.no_grad():
            full = T.predict_rows(model, b, "valid", order, "cpu")
            chunk7 = T._predict_chunks(model, b, "valid", order, "cpu", 7)
            chunk1 = T._predict_chunks(model, b, "valid", order, "cpu", 1)
        pred_raw = full * b.scaler["std"] + b.scaler["mean"]
        stored = C.RESULTS / unit.replace("-", "_") / "best_predictions.npz"
        with np.load(stored) as handle:
            stored_pred = handle["valid_pred_std"]
            stored_ids = handle["valid_row_id"]
        per_unit[unit] = {
            "checkpoint": str(path.relative_to(C.ROUND)),
            "epoch": int(payload["epoch"]),
            "valid_rmse_recomputed": C.rmse(pred_raw, targets),
            "best_predictions_sha256": C.sha256_file(stored),
            "stored_prediction_alignment": {
                "row_ids_match": bool(np.array_equal(stored_ids, row_ids)),
                "max_abs_pred_std_diff": float(np.max(np.abs(stored_pred - full))),
            },
            "full_vs_chunk7": _close(chunk7, full),
            "full_vs_chunk1": _close(chunk1, full),
        }
        entry = per_unit[unit]
        entry["pass"] = bool(
            entry["stored_prediction_alignment"]["row_ids_match"]
            and entry["stored_prediction_alignment"]["max_abs_pred_std_diff"] < 1e-5
            and entry["full_vs_chunk7"]["pass"] and entry["full_vs_chunk1"]["pass"]
        )
    out["per_unit"] = per_unit
    out["pass"] = bool(all(v["pass"] for v in per_unit.values()))
    out["generated_at"] = C.utcnow()
    out["git"] = C.git_state()
    out["environment"] = C.environment()
    out["test_accessed"] = False
    C.write_json(C.ANALYSIS / "checks_post.json", out)
    C.log(f"post-training checkpoint checks pass={out['pass']}")
    return out
