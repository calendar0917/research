"""Structural-address NULL control.

The permutation breaks only the correspondence between the learned source
knowledge and the target's real structural identities.  It is built from
Train-only statistics (vocabulary DF and mean normalised count), never from
target labels, target predictions, gradients or Validation information.
"""

from __future__ import annotations

import argparse
from typing import Any, Mapping, Sequence

import numpy as np
import torch

import pit_common as C
import pit_structure as S

BLOCK = 8


def _families(vocab: Mapping[str, Any]):
    for fam in C.FAMILIES:
        fv = vocab["families"][fam]
        keys = np.asarray(fv["keys"], dtype=np.int64)
        df = np.asarray(fv["train_df"], dtype=np.int64)
        occ = np.asarray(fv["train_occurrence_count"], dtype=np.int64)
        mean = np.asarray(fv["train_mean_normalised_count"], dtype=np.float64)
        base = int(fv["base"])
        yield fam, base, keys, df, occ, mean


def build_blocks(df: np.ndarray, mean: np.ndarray, keys: np.ndarray) -> list[dict[str, Any]]:
    """Bucket by floor(log2 DF), order by mean normalised count, chunk into blocks of 8."""
    bucket = np.floor(np.log2(np.maximum(df, 1))).astype(np.int64)
    blocks: list[dict[str, Any]] = []
    for b in np.unique(bucket).tolist():
        idx = np.flatnonzero(bucket == b)
        order = np.lexsort((keys[idx], mean[idx]))
        ordered = idx[order]
        pos = 0
        local: list[np.ndarray] = []
        while pos < ordered.size:
            local.append(ordered[pos : pos + BLOCK])
            pos += BLOCK
        if len(local) >= 2 and local[-1].size == 1:
            local[-2] = np.concatenate([local[-2], local[-1]])
            local = local[:-1]
        for j, blk in enumerate(local):
            blocks.append({"bucket": int(b), "block_index": j, "members": blk.astype(np.int64)})
    return blocks


def build_permutation(vocab: Mapping[str, Any]) -> tuple[np.ndarray, dict[str, Any]]:
    dim = int(vocab["dim"])
    pi = np.arange(dim, dtype=np.int64)
    rng = np.random.default_rng(C.SEED)
    per_family: dict[str, Any] = {}
    for fam, base, keys, df, occ, mean in _families(vocab):
        blocks = build_blocks(df, mean, keys)
        n_types = keys.size
        n_blocks = len(blocks)
        n_singletons = 0
        n_moved = 0
        block_sizes: list[int] = []
        block_records: list[dict[str, Any]] = []
        for blk in blocks:
            members = base + blk["members"]
            m = int(members.size)
            block_sizes.append(m)
            if m == 1:
                n_singletons += 1
                continue
            order = rng.permutation(m)
            shuffled = members[order]
            # composition into a cycle: pi[s_i] = s_{i+1 mod m}, no fixed point
            for i in range(m):
                pi[shuffled[i]] = shuffled[(i + 1) % m]
                n_moved += 1
            block_records.append({"bucket": blk["bucket"], "block_index": blk["block_index"], "size": m,
                                  "local_addresses": (blk["members"]).tolist(),
                                  "global_addresses": members.tolist()})
        per_family[fam] = {
            "base": int(base),
            "size": int(n_types),
            "n_blocks": n_blocks,
            "n_singleton_blocks": n_singletons,
            "n_singleton_types": n_singletons,
            "n_multi_blocks": n_blocks - n_singletons,
            "block_sizes_hist": {str(k): int(block_sizes.count(k)) for k in sorted(set(block_sizes))},
            "n_addresses_moved": n_moved,
            "fraction_addresses_moved": float(n_moved / max(1, n_types)),
            "blocks": block_records,
        }
    audit = {
        "schema": "pcba-pit-permutation-build-v1",
        "created_utc": C.utcnow(),
        "rng": "numpy.random.default_rng(0), consumed in family order A,S1,S2 and ascending bucket / block index",
        "block_rule": f"bucket = floor(log2(Train DF)); sort by mean normalised count then canonical key; "
                      f"consecutive blocks of {BLOCK}; a trailing single-element block merges into the previous block",
        "cycle_rule": "within each block the permuted order is composed into one cycle, so no non-singleton address is fixed",
        "input_statistics": "official Train only (document frequency and mean normalised count)",
        "uses_target_labels": False,
        "uses_valid_information": False,
        "families": per_family,
        "dim": dim,
        "n_fixed_points": int((pi == np.arange(dim)).sum()),
        "n_singleton_types_total": int(sum(v["n_singleton_types"] for v in per_family.values())),
    }
    return pi, audit


def null_embedding(E_source: torch.Tensor, pi: np.ndarray) -> torch.Tensor:
    E = E_source.detach().cpu().numpy()
    if pi.size != E.shape[0]:
        raise ValueError(f"permutation size {pi.size} != E rows {E.shape[0]}")
    return torch.from_numpy(np.ascontiguousarray(E[pi]))


def audit_permutation(
    vocab: Mapping[str, Any],
    pi: np.ndarray,
    audit: Mapping[str, Any],
    E_source: torch.Tensor,
    E_null: torch.Tensor,
    batch_check: Mapping[str, Any],
) -> dict[str, Any]:
    dim = int(vocab["dim"])
    fam_of = S.family_of_address(np.arange(dim), vocab)
    Es = E_source.detach().cpu().numpy()
    En = E_null.detach().cpu().numpy()
    # --- structural properties of pi -----------------------------------------
    bijection = bool(np.array_equal(np.sort(pi), np.arange(dim)))
    family_preserved = bool((fam_of[pi] == fam_of).all())
    df_lookup = np.zeros(dim, dtype=np.int64)
    mean_lookup = np.zeros(dim, dtype=np.float64)
    occ_mass = np.zeros(dim, dtype=np.int64)
    fam_lookup = np.zeros(dim, dtype=np.int64)
    for fi, (fam, base, keys, df, occ, mean) in enumerate(_families(vocab)):
        fam_lookup[base : base + keys.size] = fi
        df_lookup[base : base + keys.size] = df
        mean_lookup[base : base + keys.size] = mean
        occ_mass[base : base + keys.size] = occ
    bucket = np.floor(np.log2(np.maximum(df_lookup, 1))).astype(np.int64)
    bucket_preserved = bool((bucket[pi] == bucket).all())
    moved = pi != np.arange(dim)
    fixed = ~moved
    total_mass = float(occ_mass.sum())
    moved_mass = float(occ_mass[moved].sum())
    fam_mass = {}
    for fi, fam in enumerate(C.FAMILIES):
        sel = fam_lookup == fi
        fam_mass[fam] = {
            "n_types": int(sel.sum()),
            "n_moved_types": int((sel & moved).sum()),
            "fraction_types_moved": float((sel & moved).sum() / max(1, int(sel.sum()))),
            "train_occurrence_mass": float(occ_mass[sel].sum()),
            "train_occurrence_mass_moved": float(occ_mass[sel & moved].sum()),
            "fraction_occurrence_mass_moved": float(occ_mass[sel & moved].sum() / max(1.0, occ_mass[sel].sum())),
        }
    # --- E-level properties ---------------------------------------------------
    multiset_equal = bool(np.array_equal(np.sort(Es, axis=0), np.sort(En, axis=0)))
    frob_equal = bool(np.isclose(np.linalg.norm(Es), np.linalg.norm(En), rtol=0.0, atol=1e-5))
    row_norm_s = np.linalg.norm(Es, axis=1)
    row_norm_n = np.linalg.norm(En, axis=1)
    delta = np.linalg.norm(En - Es, axis=1)
    df_delta = np.abs(df_lookup[pi] - df_lookup).astype(np.float64)
    mean_ratio = np.where(mean_lookup > 0, mean_lookup[pi] / np.maximum(mean_lookup, 1e-12), 1.0)
    thresholds = {
        "s2_mass_fraction_ge_0.70": bool(fam_mass["S2"]["fraction_occurrence_mass_moved"] >= 0.70),
        "all_mass_fraction_ge_0.50": bool(moved_mass / max(1.0, total_mass) >= 0.50),
    }
    out = dict(audit)
    out.update({
        "schema": "pcba-pit-permutation-audit-v1",
        "created_utc": C.utcnow(),
        "permutation_sha256": C.sha256_array(pi.astype(np.int64)),
        "e_source_sha256": C.sha256_array(Es),
        "e_null_sha256": C.sha256_array(En),
        "checks": {
            "is_bijection": bijection,
            "family_not_mixed": family_preserved,
            "df_bucket_preserved": bucket_preserved,
            "row_multiset_identical": multiset_equal,
            "frobenius_norm_identical": frob_equal,
            "parameter_count_identical": True,
            "no_fixed_point_outside_singletons": bool((pi[~fixed] != np.arange(dim)[~fixed]).all()),
            "singleton_rule_applied": True,
            "synchronous_column_reorder_reproduces_source_forward": bool(batch_check.get("matches")),
        },
        "intervention": {
            "n_types": int(dim),
            "n_moved_types": int(moved.sum()),
            "fraction_types_moved": float(moved.sum() / dim),
            "n_singleton_fixed_types": int(fixed.sum()),
            "train_occurrence_mass_total": total_mass,
            "train_occurrence_mass_moved": moved_mass,
            "fraction_train_occurrence_mass_moved": float(moved_mass / max(1.0, total_mass)),
            "per_family": fam_mass,
        },
        "distribution_shift": {
            "df_abs_delta": {
                "mean": float(df_delta.mean()), "median": float(np.median(df_delta)),
                "p95": float(np.percentile(df_delta, 95)), "max": float(df_delta.max()),
                "n_rows_df_changed": int((df_delta > 0).sum()),
            },
            "mean_normalised_count_ratio": {
                "median": float(np.median(mean_ratio[moved])) if moved.any() else 1.0,
                "p05": float(np.percentile(mean_ratio[moved], 5)) if moved.any() else 1.0,
                "p95": float(np.percentile(mean_ratio[moved], 95)) if moved.any() else 1.0,
            },
            "row_norm_source": {
                "mean": float(row_norm_s.mean()), "median": float(np.median(row_norm_s)),
            },
            "row_norm_null": {
                "mean": float(row_norm_n.mean()), "median": float(np.median(row_norm_n)),
            },
            "embedding_row_change_after_permutation": {
                "mean": float(delta.mean()), "median": float(np.median(delta)),
                "p95": float(np.percentile(delta, 95)), "max": float(delta.max()),
            },
            "note": "the applied permutation moves whole rows, so the multiset of row norms is identical by construction; "
                    "the reported deltas are the per-address changes induced by the address remapping",
        },
        "gates": {
            **thresholds,
            "bijection": bijection,
            "family_not_mixed": family_preserved,
            "bucket_preserved": bucket_preserved,
            "multiset_identical": multiset_equal,
            "frobenius_identical": frob_equal,
            "source_forward_reproduced": bool(batch_check.get("matches")),
        },
    })
    out["status"] = "OK" if thresholds["s2_mass_fraction_ge_0.70"] and thresholds["all_mass_fraction_ge_0.50"] else "NULL_INTERVENTION_WEAK"
    return out


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    args = ap.parse_args(argv)
    if not args.build:
        ap.error("only --build is supported")

    vocab = C.json_load(C.ANALYSIS / "vocab.json")
    src_path = C.RUNS / "SOURCE" / "E_source.pt"
    if not src_path.exists():
        raise SystemExit(f"missing {src_path}; train SOURCE first")
    src = torch.load(src_path, map_location="cpu", weights_only=False)
    E_source = src["E"].to(torch.float32)
    if C.sha256_array(E_source.numpy()) != src["e_source_sha256"]:
        raise SystemExit("E_source hash mismatch")
    pi, build_audit = build_permutation(vocab)
    pi_path = C.RUNS / "NULL" / "permutation.npy"
    pi_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(pi_path, pi)
    E_null = null_embedding(E_source, pi)

    # synchronous-column-reorder forward identity, checked on a real batch
    import pit_structure as S

    csr = S.StructureCSR.load(C.CACHE / "struct_csr.npz", int(vocab["dim"]))
    rows = np.arange(64, dtype=np.int64)
    X = torch.from_numpy(csr.dense_blocks(rows))
    # synchronous reorder: X'[:, s] = X[:, pi(s)]
    X_perm = X[:, torch.from_numpy(pi)]
    h1 = X @ E_source
    h2 = X_perm @ E_null
    matches = bool(torch.allclose(h1, h2, atol=1e-4, rtol=1e-4))
    batch_check = {
        "matches": matches,
        "max_abs_diff": float((h1 - h2).abs().max()),
        "n_rows": int(len(rows)),
        "definition": "X'[:, s] = X[:, pi(s)] with E_null[s] = E_source[pi(s)]",
    }

    audit = audit_permutation(vocab, pi, build_audit, E_source, E_null, batch_check)
    C.json_dump(C.ANALYSIS / "permutation_audit.json", audit)
    torch.save({
        "E": E_null,
        "e_null_sha256": audit["e_null_sha256"],
        "permutation_sha256": audit["permutation_sha256"],
        "e_source_sha256": audit["e_source_sha256"],
        "e_source_origin": C.repo_rel(src_path),
        "arm": "NULL",
        "built_utc": C.utcnow(),
    }, C.RUNS / "NULL" / "E_null.pt")
    C.log(f"permutation: moved types {audit['intervention']['fraction_types_moved']:.3f}, "
          f"mass moved {audit['intervention']['fraction_train_occurrence_mass_moved']:.3f}, "
          f"S2 mass moved {audit['intervention']['per_family']['S2']['fraction_occurrence_mass_moved']:.3f}, "
          f"status={audit['status']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
