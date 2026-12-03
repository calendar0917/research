"""CPU preparation of the frozen real-data structure families (section 5).

Produces ``analysis/structure_families.json`` (candidate pools, beam trace,
selected families, per-substructure support), ``analysis/split_manifest.json``
(source/support/query identities) and ``data/structure_index.npz`` (the
substructure bitmasks needed to re-run the beam deterministically).

No label is read or used here.
"""

from __future__ import annotations

import time
from typing import Any, Sequence

import numpy as np

import rspl_common as C
import rspl_data as D
import rspl_programs as P


def pack_mask(mask: int, n: int) -> np.ndarray:
    return np.frombuffer(int(mask).to_bytes((n + 7) // 8, "little"), dtype=np.uint8)


def unpack_mask(arr: np.ndarray, n: int) -> int:
    return int.from_bytes(np.asarray(arr, dtype=np.uint8).tobytes(), "little")


def key_to_text(key: Sequence[int]) -> str:
    return "|".join(str(int(x)) for x in key)


def text_to_key(text: str) -> tuple[int, ...]:
    return tuple(int(x) for x in text.split("|"))


def prepare(force: bool = False) -> dict[str, Any]:
    t0 = time.perf_counter()
    data = D.load_real(with_scaffolds=True)
    train = data.graphs["train"]
    n = len(train)
    C.log(f"loaded {n} Train / {len(data.graphs['valid'])} Valid graphs")

    masks: dict[str, dict[tuple[int, ...], int]] = {}
    occurrence_stats: dict[str, Any] = {}
    for template in ("P5", "T5"):
        t = time.perf_counter()
        masks[template] = P.key_masks(train, template)
        occurrence_stats[template] = {
            "distinct_keys": len(masks[template]),
            "total_occurrences": int(sum(len(P.enumerate_template(g, template)) for g in train)),
            "seconds": time.perf_counter() - t,
        }
        C.log(f"{template}: {occurrence_stats[template]['distinct_keys']} keys, "
              f"{occurrence_stats[template]['total_occurrences']} occurrences "
              f"({occurrence_stats[template]['seconds']:.1f}s)")

    pools = {template: P.candidate_pool(masks[template]) for template in ("P5", "T5")}
    C.log(f"candidate pools: P5 {len(pools['P5'])}, T5 {len(pools['T5'])}")

    interest: set[tuple[int, ...]] = set()
    for template in ("P5", "T5"):
        for key in pools[template]:
            interest.update(P.H_substructure_keys(template, key))
    t = time.perf_counter()
    sub_masks = P.substructure_key_masks(train, interest)
    sub_seconds = time.perf_counter() - t
    C.log(f"substructure masks: {len(interest)} keys in {sub_seconds:.1f}s")

    scaffold_ids, scaffold_vocab = P._scaffold_ids(data.scaffolds["train"])
    t = time.perf_counter()
    families, trace = P.beam_search(pools, masks, scaffold_ids, n, sub_masks)
    beam_seconds = time.perf_counter() - t
    C.log(f"beam search: {beam_seconds:.1f}s -> " + ", ".join(f"{f.role}={f.key}" for f in families))

    canonical = [C.canonical_smiles(s) for s in data.smiles["train"]]
    support_query = {}
    for family in families:
        sel = P.select_support_query(train, data.scaffolds["train"], canonical, family.exclusive_mask, family.role)
        support_query[family.role] = sel
        C.log(f"{family.role}: exclusive {P.supports(family.exclusive_mask)} graphs, "
              f"{family.exclusive_scaffolds} scaffolds; support/query chosen")

    union = 0
    for family in families:
        union |= family.mask
    source_mask = ((1 << n) - 1) & ~union
    split = P.source_split(data.scaffolds["train"], source_mask)

    # every SourceFit row must be free of all four complete target structures
    for i in split["source_fit_rows"]:
        for family in families:
            if P._mask_graphs(family.mask, n)[i]:
                raise RuntimeError(f"source fit row {i} contains {family.role}")

    substructure_support = {}
    for family in families:
        entries = []
        for sub_key in P.H_substructure_keys(family.template, family.key):
            mask = sub_masks[sub_key]
            entries.append({
                "key": [int(x) for x in sub_key],
                "support_source_pool": P.popcount(mask & source_mask),
                "support_all_train": P.popcount(mask),
                "mask_hex": pack_mask(mask, n).tobytes().hex(),
            })
        substructure_support[family.role] = entries

    families_json = {
        "schema": C.SCHEMA_FAMILIES,
        "round": C.ROUND_ID,
        "isolated_cache_sha256": data.sha256,
        "n_train_graphs": n,
        "n_scaffolds": len(scaffold_vocab),
        "templates": {name: [list(e) for e in edges] for name, edges in C.TEMPLATES.items()},
        "occurrence_stats": occurrence_stats,
        "candidate_pools": {
            template: [
                {
                    "key": [int(x) for x in key],
                    "document_frequency": P.supports(masks[template][key]),
                    **P.H_from_key(template, key),
                    "mask_hex": pack_mask(masks[template][key], n).tobytes().hex(),
                }
                for key in pools[template]
            ]
            for template in ("P5", "T5")
        },
        "interest_substructures": sorted([list(k) for k in interest]),
        "substructure_index": "data/structure_index.npz",
        "beam_trace": trace,
        "families": [family.as_json() for family in families],
        "substructure_support": substructure_support,
        "support_selection": {
            role: {
                "support_rows": sel["support"],
                "query_rows": sel["query"],
                "scaffold_sha256": sel["scaffold_sha256"],
            }
            for role, sel in support_query.items()
        },
        "source_pool": {
            "n_graphs": split["n_source"],
            "n_source_dev": split["n_dev"],
            "n_source_fit": split["n_fit"],
            "dev_fraction_target": 0.10,
        },
        "hours": time.perf_counter() - t0,
    }

    split_manifest = {
        "schema": C.SCHEMA_SPLIT,
        "round": C.ROUND_ID,
        "isolated_cache_sha256": data.sha256,
        "n_train_graphs": n,
        "row_ids": [int(x) for x in data.row_ids["train"].tolist()],
        "scaffold_ids": scaffold_ids.tolist(),
        "scaffold_vocab": scaffold_vocab,
        "source_mask_hex": pack_mask(source_mask, n).tobytes().hex(),
        "source_pool": {"n_graphs": split["n_source"], "n_source_fit": split["n_fit"],
                        "n_source_dev": split["n_dev"]},
        "source_pool_rows": split["source_rows"],
        "source_fit_rows": split["source_fit_rows"],
        "source_dev_rows": split["source_dev_rows"],
        "families": {
            family.role: {
                "template": family.template,
                "canonical_key": [int(x) for x in family.key],
                "exclusive_mask_hex": pack_mask(family.exclusive_mask, n).tobytes().hex(),
                "support_rows": support_query[family.role]["support"],
                "query_rows": support_query[family.role]["query"],
            }
            for family in families
        },
        "support_query_scaffold_overlap": {
            role: len(
                {data.scaffolds["train"][i] for i in sel["support"]}
                & {data.scaffolds["train"][i] for i in sel["query"]}
            )
            for role, sel in support_query.items()
        },
        "sha256": {
            "row_id": C.sha256_array(data.row_ids["train"]),
            "labels": C.sha256_array(data.labels["train"]),
        },
    }

    C.write_json(C.ANALYSIS / "structure_families.json", families_json)
    C.write_json(C.ANALYSIS / "split_manifest.json", split_manifest)
    sub_keys = sorted(sub_masks)
    C.atomic_write_npz(C.DATA / "structure_index.npz", {
        "keys": np.asarray([key_to_text(k) for k in sub_keys], dtype="<U64"),
        "masks": np.stack([pack_mask(sub_masks[k], n) for k in sub_keys]) if sub_keys else np.zeros((0, (n + 7) // 8), np.uint8),
        "n_graphs": np.asarray([n], dtype=np.int64),
    })
    return {"families": families_json, "split": split_manifest,
            "support_query": support_query, "masks": masks, "sub_masks": sub_masks,
            "pools": pools, "split_rows": split, "scaffold_ids": scaffold_ids,
            "substructure_support": substructure_support, "sub_seconds": sub_seconds,
            "beam_seconds": beam_seconds, "n_train": n, "scaffolds": scaffold_vocab}


def load_families() -> dict[str, Any]:
    return C.read_json(C.ANALYSIS / "structure_families.json")


def load_split() -> dict[str, Any]:
    return C.read_json(C.ANALYSIS / "split_manifest.json")


def rebuild_masks(which: str = "candidate") -> tuple[dict[str, dict[tuple[int, ...], int]], int]:
    """Rebuild the in-memory bitmask indexes from the saved artifacts."""
    fam = load_families()
    n = int(fam["n_train_graphs"])
    out: dict[str, dict[tuple[int, ...], int]] = {"P5": {}, "T5": {}}
    for template in ("P5", "T5"):
        for row in fam["candidate_pools"][template]:
            out[template][tuple(row["key"])] = unpack_mask(np.frombuffer(bytes.fromhex(row["mask_hex"]), dtype=np.uint8), n)
    return out, n
