"""Stage 0 preparation for SRR-v0.

One command builds, in order:

1. data identity checks (isolated Train/Valid cache only);
2. Train-only dictionary discovery and frozen selection;
3. exact role registry (automorphism orbits + radius-2 eligibility);
4. all Train/Valid matches, greedy structure codes, independent decoding;
5. decoder-based rematching and exact prediction-cache construction;
6. coverage/reconstruction/instance manifests;
7. dictionary visualisation;
8. the correctness check suite;
9. the organisation-contrast gate.

No label is used for discovery, selection, roles, covers or the null gate.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

import srr_codec as K
import srr_common as C
import srr_dict as D
import srr_enum as E
import srr_graph as G
import srr_match as M
import srr_response as R


def _dictionary_json_bytes(dictionary: D.Dictionary) -> tuple[int, str]:
    entries = []
    for t in range(dictionary.n_types):
        info = dictionary.type_info(t)
        roles = []
        for rid in info["eligible_roles"]:
            roles.append(dictionary.role_info(int(rid)))
        entries.append({**info, "roles": roles})
    import json
    payload = {
        "schema": C.SCHEMA_DICTIONARY,
        "content_sha256": dictionary.content_sha256,
        "selection": {
            "min_document_frequency_non_single": C.MIN_DOC_FREQ,
            "max_per_size": C.MAX_PER_SIZE,
            "max_non_single_entries": C.MAX_NON_SINGLE,
            "order": "document frequency desc, canonical key asc",
        },
        "entries": entries,
    }
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return len(text.encode("utf-8")), C.sha256_text(text)


def _verify_dictionary_sources(dictionary: D.Dictionary,
                               train_graphs: Sequence[G.RawGraph]) -> dict[str, Any]:
    bad: list[dict[str, Any]] = []
    checked = 0
    for t in range(dictionary.n_types):
        row = int(dictionary.source_row[t])
        nodes = [int(x) for x in dictionary.source_nodes[t] if x >= 0]
        graph = train_graphs[row]
        key = E.canonical_key(graph, nodes)
        expected = (int(dictionary.node_code[t]), int(dictionary.edge_code[t]))
        ok = key == expected
        canonical = [int(x) for x in dictionary.source_canonical[t] if x >= 0]
        k = int(dictionary.k[t])
        structure = E.encode_structure(expected[0], expected[1], k)
        ok = ok and len(canonical) == k
        if ok:
            ok = bool(np.array_equal(np.asarray(graph.node_label[canonical], dtype=np.int64),
                                     structure["node_labels"].astype(np.int64)))
        if ok:
            adj = graph.adjacency()
            for i in range(k):
                for j in range(i + 1, k):
                    a, b = canonical[i], canonical[j]
                    if int(structure["edge_matrix"][i, j]) != int(adj[a, b]):
                        ok = False
        if not ok:
            bad.append({"type_id": t, "row": row, "nodes": nodes,
                        "key": list(key), "expected": list(expected)})
        checked += 1
    return {"checked": int(checked), "bad": bad[:20], "n_bad": len(bad),
            "passes": not bad}


def _empty_split_stats() -> dict[str, int]:
    keys = [
        "n_graphs", "n_atoms", "n_bonds", "n_instances",
        "n_instances_1", "n_instances_2", "n_instances_3",
        "n_instances_4", "n_instances_5",
        "n_instances_nonsingle", "n_instances_2plus",
        "atom_any", "atom_nonsingle", "bond_any", "bond_nonsingle",
        "x_nonzero_rows", "x_nonzero_entries",
        "cover_instances", "cover_instances_1", "cover_instances_2",
        "cover_instances_3", "cover_instances_4", "cover_instances_5",
        "residual_nodes", "residual_bonds",
        "baseline_bytes", "cover_bytes",
        "atom_covered_selected", "bond_covered_selected",
        "fallback_atoms", "fallback_molecules",
        "unseen_label_atoms", "unseen_label_molecules",
    ]
    return {key: 0 for key in keys}


def _add_stats(acc: dict[str, int], result: M.MatchResult, cover: K.CoverResult,
               *, unseen_labels: set[int] | None = None) -> None:
    g = result.graph
    acc["n_graphs"] += 1
    acc["n_atoms"] += g.n
    acc["n_bonds"] += g.n_edges
    acc["n_instances"] += len(result.instances)
    for k in range(1, 6):
        n = sum(1 for o in result.instances if o.k == k)
        acc[f"n_instances_{k}"] += n
        acc[f"cover_instances_{k}"] += cover.selected_by_size.get(k, 0)
    acc["n_instances_nonsingle"] += sum(1 for o in result.instances if o.k > 1)
    acc["n_instances_2plus"] += sum(1 for o in result.instances if o.k >= 2)
    acc["atom_any"] += cover.atom_covered_any
    acc["atom_nonsingle"] += cover.atom_covered_nonsingle
    acc["bond_any"] += cover.bond_covered_any
    acc["bond_nonsingle"] += cover.bond_covered_nonsingle
    acc["x_nonzero_rows"] += result.nonzero_rows
    acc["x_nonzero_entries"] += result.nonzero_entries
    acc["cover_instances"] += len(cover.selected)
    acc["residual_nodes"] += cover.n_res_nodes
    acc["residual_bonds"] += cover.n_res_edges
    acc["baseline_bytes"] += cover.baseline_bytes
    acc["cover_bytes"] += cover.cover_bytes
    acc["atom_covered_selected"] += cover.atom_covered_by_selected
    acc["bond_covered_selected"] += cover.bond_covered_by_selected
    no_role = int(np.sum(~np.any(result.x > 0, axis=1)))
    acc["fallback_atoms"] += no_role
    if no_role:
        acc["fallback_molecules"] += 1
    if unseen_labels:
        label = g.node_label
        affected = np.isin(label, list(unseen_labels))
        n = int(affected.sum())
        acc["unseen_label_atoms"] += n
        if n:
            acc["unseen_label_molecules"] += 1


def _finish_stats(acc: Mapping[str, int]) -> dict[str, Any]:
    out = dict(acc)
    n_atoms = max(int(out["n_atoms"]), 1)
    n_bonds = max(int(out["n_bonds"]), 1)
    n_graphs = max(int(out["n_graphs"]), 1)
    out["atom_coverage_any"] = out["atom_any"] / n_atoms
    out["atom_coverage_nonsingle"] = out["atom_nonsingle"] / n_atoms
    out["bond_coverage_any"] = out["bond_any"] / n_bonds
    out["bond_coverage_nonsingle"] = out["bond_nonsingle"] / n_bonds
    out["x_nonzero_row_fraction"] = out["x_nonzero_rows"] / n_atoms
    out["fallback_atom_fraction"] = out["fallback_atoms"] / n_atoms
    out["fallback_molecule_fraction"] = out["fallback_molecules"] / n_graphs
    out["unseen_label_atom_fraction"] = out["unseen_label_atoms"] / n_atoms
    out["unseen_label_molecule_fraction"] = out["unseen_label_molecules"] / n_graphs
    out["residual_node_fraction"] = out["residual_nodes"] / n_atoms
    out["residual_bond_fraction"] = out["residual_bonds"] / n_bonds
    out["compression_fraction"] = out["cover_bytes"] / max(int(out["baseline_bytes"]), 1)
    out["mean_instances_per_graph"] = out["n_instances"] / n_graphs
    out["mean_code_bytes_per_graph"] = out["cover_bytes"] / n_graphs
    return out


def _save_visualisation(dictionary: D.Dictionary) -> dict[str, Any]:
    rows = D.visualisation(dictionary, per_size=5)
    C.write_json(C.ANALYSIS / "dictionary_examples.json", rows)
    lines = ["# Representative real dictionary structures (top 5 per size by document frequency)", ""]
    for row in rows:
        k = row["k"]
        lines.append(f"## k={k} type {row['type_id']}")
        lines.append(f"- doc_freq {row['doc_freq']}, occ_freq {row['occ_freq']}")
        lines.append(f"- node categories (canonical slot order): {', '.join(row['node_categories'])}")
        edges = []
        mat = np.asarray(row["edge_matrix"])
        for i in range(k):
            for j in range(i + 1, k):
                if mat[i, j]:
                    edges.append(f"{i}-{j}:{D.bond_text(int(mat[i, j]))}")
        lines.append(f"- bonds: {', '.join(edges) if edges else '(none)'}")
        lines.append(f"- slot orbits: {row['slot_orbit']}")
        lines.append(f"- response roles (eligible slots): {row['slot_role']}")
        lines.append(f"- source Train row {row['source_row']}, nodes {row['source_nodes']}")
        lines.append("")
    C.atomic_write_text(C.ANALYSIS / "dictionary_examples.md", "\n".join(lines) + "\n")
    # optional drawing; text is the primary record
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import networkx as nx

        n = len(rows)
        cols = 4
        rows_n = int(np.ceil(n / cols))
        fig, axes = plt.subplots(rows_n, cols, figsize=(3.4 * cols, 3.1 * rows_n))
        axes = np.atleast_1d(axes).reshape(-1)
        for ax, row in zip(axes, rows):
            k = int(row["k"])
            g = nx.Graph()
            for i in range(k):
                g.add_node(i)
            mat = np.asarray(row["edge_matrix"])
            for i in range(k):
                for j in range(i + 1, k):
                    if mat[i, j]:
                        g.add_edge(i, j, label=D.bond_text(int(mat[i, j])))
            pos = nx.circular_layout(g) if k > 1 else {0: (0, 0)}
            nx.draw_networkx_nodes(g, pos, node_size=620, node_color="#dfe9f5", ax=ax)
            nx.draw_networkx_edges(g, pos, width=1.4, ax=ax)
            labels = {i: row["node_categories"][i].replace("c", "C").replace("/q", "/q") for i in range(k)}
            nx.draw_networkx_labels(g, pos, labels=labels, font_size=6, ax=ax)
            if g.number_of_edges():
                nx.draw_networkx_edge_labels(g, pos, edge_labels=nx.get_edge_attributes(g, "label"),
                                             font_size=6, ax=ax)
            ax.set_title(f"k={k} type {row['type_id']}  doc={row['doc_freq']} occ={row['occ_freq']}",
                         fontsize=7)
            ax.axis("off")
        for ax in axes[n:]:
            ax.axis("off")
        fig.tight_layout()
        fig.savefig(C.FIGURES / "dictionary_examples.png", dpi=180)
        plt.close(fig)
        png = C.FIGURES / "dictionary_examples.png"
        return {"figure": str(png), "sha256": C.sha256_file(png), "rows": len(rows)}
    except Exception as exc:  # pragma: no cover - visual aid only
        C.log(f"dictionary figure skipped: {type(exc).__name__}: {exc}")
        return {"figure": None, "rows": len(rows), "error": f"{type(exc).__name__}: {exc}"}


def prepare(*, limit_train: int | None = None, limit_valid: int | None = None,
            skip_checks: bool = False, skip_null: bool = False,
            log_every: int = 500) -> dict[str, Any]:
    t_start = time.perf_counter()
    timings: dict[str, float] = {}
    data = C.raw_cached()
    train_graphs = G.all_graphs(data, "train")
    valid_graphs = G.all_graphs(data, "valid")
    if limit_train is not None:
        train_graphs = train_graphs[: int(limit_train)]
    if limit_valid is not None:
        valid_graphs = valid_graphs[: int(limit_valid)]
    timings["data_load"] = time.perf_counter() - t_start
    C.log(f"data: {len(train_graphs)} Train / {len(valid_graphs)} Valid graphs; "
          f"{sum(g.n for g in train_graphs)} / {sum(g.n for g in valid_graphs)} atoms")

    t = time.perf_counter()
    discovered = D.discover(train_graphs, log_every=log_every)
    selected = D.select(discovered)
    dictionary: D.Dictionary = selected["dictionary"]
    timings["dictionary_discovery"] = time.perf_counter() - t
    dictionary.role_sha256 = D.role_registry_hash(dictionary)
    source_check = _verify_dictionary_sources(dictionary, train_graphs)
    if not source_check["passes"]:
        raise RuntimeError(f"dictionary source verification failed: {source_check['bad'][:3]}")
    dict_meta = D.save(dictionary)
    C.log(f"dictionary frozen: {dictionary.n_types} types / {dictionary.n_roles} roles; "
          f"by size {dict_meta['types_by_size']}")
    dict_json_bytes, dict_json_sha = _dictionary_json_bytes(dictionary)
    vis = _save_visualisation(dictionary)
    idx = M.DictionaryIndex(dictionary)

    # ------------------------------------------------------------------
    # matching + codec + decoder rematching
    # ------------------------------------------------------------------
    single_labels = {
        int(E.decode_node_code(int(dictionary.node_code[t]), 1)[0])
        for t in np.where(dictionary.k == 1)[0]
    }
    unseen_labels = {
        int(x) for g in valid_graphs for x in np.unique(g.node_label)
        if int(x) not in single_labels
    }
    C.log(f"Valid node labels unseen in the Train single-node dictionary: {sorted(unseen_labels)}")

    split_payload: dict[str, dict[str, np.ndarray]] = {}
    split_stats: dict[str, dict[str, Any]] = {}
    split_report: dict[str, Any] = {}
    all_codes: list[bytes] = []
    code_rows: list[dict[str, Any]] = []
    for split, graphs in (("train", train_graphs), ("valid", valid_graphs)):
        t_split = time.perf_counter()
        results: list[M.MatchResult] = []
        acc = _empty_split_stats()
        cover_rows = []
        code_bytes: list[bytes] = []
        mismatches = 0
        for i, graph in enumerate(graphs):
            result = M.match_graph(graph, idx)
            cover = K.cover_graph(dictionary, graph, result.instances)
            decoded = K.decode(dictionary, cover.code)
            ok_addressing = G.exact_same_addressing(decoded, graph)
            ok_unordered = G.exact_same_unordered(decoded, graph)
            if not (ok_addressing and ok_unordered):
                raise RuntimeError(f"{split} graph {i}: decoder is not exact")
            re_result = M.match_graph(decoded, idx)
            same_x = bool(np.array_equal(result.x, re_result.x))
            same_inst = (len(result.instances) == len(re_result.instances)
                         and all(a.type_id == b.type_id and a.nodes == b.nodes
                                 for a, b in zip(result.instances, re_result.instances)))
            if not (same_x and same_inst):
                mismatches += 1
                raise RuntimeError(f"{split} graph {i}: decoder rematch differs")
            _add_stats(acc, re_result, cover, unseen_labels=unseen_labels)
            results.append(re_result)
            code_bytes.append(cover.code)
            cover_rows.append({
                "row": i,
                "row_id": int(graph.row_id),
                "n_atoms": int(graph.n),
                "n_bonds": int(graph.n_edges),
                "n_instances": len(re_result.instances),
                "n_nonzero_entries": int(re_result.nonzero_entries),
                "n_nonzero_rows": int(re_result.nonzero_rows),
                "cover_instances": len(cover.selected),
                "residual_nodes": int(cover.n_res_nodes),
                "residual_bonds": int(cover.n_res_edges),
                "baseline_bytes": int(cover.baseline_bytes),
                "cover_bytes": int(cover.cover_bytes),
                "atom_covered_any": int(cover.atom_covered_any),
                "atom_covered_nonsingle": int(cover.atom_covered_nonsingle),
                "bond_covered_any": int(cover.bond_covered_any),
                "bond_covered_nonsingle": int(cover.bond_covered_nonsingle),
            })
            if log_every and (i + 1) % log_every == 0:
                C.log(f"{split} {i + 1}/{len(graphs)} graphs; "
                      f"cover {acc['cover_bytes']}/{acc['baseline_bytes']} bytes; "
                      f"elapsed {time.perf_counter() - t_split:.1f}s")
        payload = M.assemble_split(results, graphs, dictionary)
        payload.update({
            "row_id": np.asarray([g.row_id for g in graphs], dtype=np.int64),
            "target_raw": np.asarray([data["targets_raw"][split][g.row_index] for g in graphs],
                                     dtype=np.float64),
            "y_std": np.asarray([data["y_fit"][split][g.row_index] for g in graphs],
                                dtype=np.float64),
            "baseline_bytes": np.asarray([r["baseline_bytes"] for r in cover_rows], dtype=np.int64),
            "cover_bytes": np.asarray([r["cover_bytes"] for r in cover_rows], dtype=np.int64),
            "cover_instances": np.asarray([r["cover_instances"] for r in cover_rows], dtype=np.int64),
            "residual_nodes": np.asarray([r["residual_nodes"] for r in cover_rows], dtype=np.int64),
            "residual_bonds": np.asarray([r["residual_bonds"] for r in cover_rows], dtype=np.int64),
        })
        split_payload[split] = payload
        split_stats[split] = _finish_stats(acc)
        split_stats[split]["decoder_rematch_mismatches"] = int(mismatches)
        split_stats[split]["n_unseen_single_types"] = len(unseen_labels)
        split_stats[split]["unseen_single_types"] = sorted(unseen_labels)
        split_report[split] = {"stats": split_stats[split], "per_graph": cover_rows}
        # concatenated code bytes
        code_ptr = np.zeros(len(code_bytes) + 1, dtype=np.int64)
        for j, blob in enumerate(code_bytes):
            code_ptr[j + 1] = code_ptr[j] + len(blob)
        split_payload[split]["code_ptr"] = code_ptr
        split_payload[split]["code_data"] = np.frombuffer(b"".join(code_bytes), dtype=np.uint8)
        all_codes.extend(code_bytes)
        timings[f"match_codec_{split}"] = time.perf_counter() - t_split
        C.log(f"{split}: {split_stats[split]['n_instances']} matches, "
              f"cover {split_stats[split]['cover_instances']} instances, "
              f"bytes {split_stats[split]['cover_bytes']}/{split_stats[split]['baseline_bytes']}, "
              f"{timings[f'match_codec_{split}']:.1f}s")

    # ------------------------------------------------------------------
    # save cache + instance + code manifests
    # ------------------------------------------------------------------
    t = time.perf_counter()
    cache: dict[str, np.ndarray] = {}
    for split in ("train", "valid"):
        for key, value in split_payload[split].items():
            cache[f"{split}_{key}"] = value
    cache["schema"] = np.asarray(C.SCHEMA_CACHE)
    cache["dictionary_sha256"] = np.asarray(dictionary.content_sha256)
    cache["role_sha256"] = np.asarray(dictionary.role_sha256)
    cache_path = C.DATA / "cache_v1.npz"
    C.atomic_write_npz(cache_path, cache)
    timings["cache_write"] = time.perf_counter() - t
    C.log(f"cache written: {cache_path} ({cache_path.stat().st_size / 1e6:.1f} MB)")

    instance_path = C.DATA / "instances_v1.npz"
    instance_payload = {"schema": np.asarray("srr-instances-v1")}
    for split in ("train", "valid"):
        p = split_payload[split]
        instance_payload.update({
            f"{split}_inst_ptr": p["inst_ptr"],
            f"{split}_inst_dict": p["inst_dict"],
            f"{split}_inst_k": p["inst_k"],
            f"{split}_inst_atoms": p["inst_atoms"],
            f"{split}_row_id": p["row_id"],
        })
    C.atomic_write_npz(instance_path, instance_payload)

    code_path = C.DATA / "codes_v1.npz"
    code_payload = {"schema": np.asarray("srr-codes-v1")}
    for split in ("train", "valid"):
        p = split_payload[split]
        code_payload.update({
            f"{split}_code_ptr": p["code_ptr"],
            f"{split}_code_data": p["code_data"],
            f"{split}_row_id": p["row_id"],
        })
    C.atomic_write_npz(code_path, code_payload)

    # role occurrence frequency is the Train sum of the role-count vector
    role_occ = np.zeros(dictionary.n_roles, dtype=np.int64)
    role_occ = np.asarray(split_payload["train"]["b"], dtype=np.int64).sum(axis=0)
    dictionary.role_occ_freq = role_occ.astype(np.int64)
    D.save(dictionary, C.DATA / "dictionary_v1.npz")
    # Re-read the final metadata: the first save happened before matching and
    # before role_occ_freq was filled.
    dict_meta = C.read_json(C.DATA / "dictionary_v1.json")
    dict_json_bytes, dict_json_sha = _dictionary_json_bytes(dictionary)

    dict_cost = {
        "npz_path": str(C.DATA / "dictionary_v1.npz"),
        "npz_bytes": int((C.DATA / "dictionary_v1.npz").stat().st_size),
        "json_bytes": int(dict_json_bytes),
        "json_sha256": dict_json_sha,
        "amortised_over_train_molecules": float(dict_json_bytes) / max(len(train_graphs), 1),
        "amortised_npz_over_train_molecules": float((C.DATA / "dictionary_v1.npz").stat().st_size)
        / max(len(train_graphs), 1),
    }

    manifest = {
        "schema": "srr-cache-manifest-v1",
        "round": C.ROUND_ID,
        "dataset": C.DATASET,
        "isolated_cache": data["path"],
        "isolated_cache_sha256": data["sha256"],
        "test_accessed": False,
        "dictionary_npz": C.sha256_file(C.DATA / "dictionary_v1.npz"),
        "dictionary_content_sha256": dictionary.content_sha256,
        "dictionary_role_sha256": dictionary.role_sha256,
        "n_types": dictionary.n_types,
        "n_roles": dictionary.n_roles,
        "types_by_size": {int(k): int(np.sum(dictionary.k == k)) for k in C.DICT_SIZES},
        "eligible_roles_by_size": {int(k): int(np.sum(dictionary.role_k == k))
                                   for k in C.DICT_SIZES},
        "dictionary_bytes": dict_cost,
        "cache": {
            "path": str(cache_path),
            "sha256": C.sha256_file(cache_path),
            "bytes": int(cache_path.stat().st_size),
            "x_dtype": str(split_payload["train"]["x"].dtype),
            "x_values_max": int(max(np.max(split_payload[s]["x"]) for s in ("train", "valid"))),
        },
        "instances": {"path": str(instance_path), "sha256": C.sha256_file(instance_path),
                      "bytes": int(instance_path.stat().st_size)},
        "codes": {"path": str(code_path), "sha256": C.sha256_file(code_path),
                  "bytes": int(code_path.stat().st_size)},
        "splits": {split: {
            "n_graphs": int(split_stats[split]["n_graphs"]),
            "n_atoms": int(split_stats[split]["n_atoms"]),
            "n_instances": int(split_stats[split]["n_instances"]),
            "decoder_rematch_mismatches": int(split_stats[split]["decoder_rematch_mismatches"]),
        } for split in ("train", "valid")},
        "codec_format_version": K.FORMAT_VERSION,
        "null_gate_pending": not skip_null,
    }
    C.write_json(C.DATA / "cache_manifest.json", manifest)

    coverage = {
        "schema": "srr-coverage-v1",
        "timings_seconds": dict(timings),
        "splits": split_stats,
        "dictionary": dict_meta,
        "dictionary_bytes": dict_cost,
        "visualisation": vis,
        "codec": {
            "strategy": "greedy max actual byte gain",
            "baseline_bytes": sum(split_stats[s]["baseline_bytes"] for s in ("train", "valid")),
            "cover_bytes": sum(split_stats[s]["cover_bytes"] for s in ("train", "valid")),
            "residual_nodes": sum(split_stats[s]["residual_nodes"] for s in ("train", "valid")),
            "residual_bonds": sum(split_stats[s]["residual_bonds"] for s in ("train", "valid")),
        },
    }
    C.write_json(C.ANALYSIS / "coverage.json", coverage)
    _write_coverage_csv(split_report)

    stage: dict[str, Any] = {
        "schema": "srr-stage0-v1",
        "round": C.ROUND_ID,
        "protocol_id": C.PROTOCOL_ID,
        "created_at": C.utcnow(),
        "git": C.git_state(),
        "environment": C.environment(),
        "data": {
            "path": data["path"], "sha256": data["sha256"],
            "splits": list(C.SPLITS), "test_accessed": False,
            "train_graphs": len(train_graphs), "valid_graphs": len(valid_graphs),
            "train_atoms": int(sum(g.n for g in train_graphs)),
            "valid_atoms": int(sum(g.n for g in valid_graphs)),
        },
        "dictionary": dict_meta,
        "dictionary_bytes": dict_cost,
        "dictionary_source_check": source_check,
        "coverage": {s: split_stats[s] for s in ("train", "valid")},
        "cache_manifest": manifest,
        "timings_seconds": timings,
        "limit_train": limit_train,
        "limit_valid": limit_valid,
    }

    # ------------------------------------------------------------------
    # correctness checks
    # ------------------------------------------------------------------
    if not skip_checks:
        import srr_checks as CH
        t = time.perf_counter()
        checks = CH.run_structure_checks(data, dictionary, split_payload, train_graphs,
                                         valid_graphs, limit_train=limit_train,
                                         limit_valid=limit_valid)
        timings["checks"] = time.perf_counter() - t
        C.write_json(C.ANALYSIS / "checks_pretrain.json", checks)
        stage["checks_pretrain"] = {"passes": checks["passes"],
                                    "groups": checks["group_passes"],
                                    "seconds": checks["seconds"]}
        C.log(f"pre-training checks: {'PASS' if checks['passes'] else 'FAIL'} "
              f"({checks['group_passes']})")
    else:
        stage["checks_pretrain"] = {"passes": None, "skipped": True}

    # ------------------------------------------------------------------
    # null gate
    # ------------------------------------------------------------------
    if not skip_null:
        t = time.perf_counter()
        init = R.init_scale(cache)
        gate = R.null_gate(cache, init["scale"])
        gate["init"] = init
        timings["null_gate"] = time.perf_counter() - t
        C.write_json(C.ANALYSIS / "null_gate.json", gate)
        stage["null_gate"] = {k: v for k, v in gate.items() if k != "relative_change_quantiles"}
        stage["null_gate"]["relative_change_quantiles"] = gate["relative_change_quantiles"]
        manifest["null_gate_pending"] = False
        manifest["null_gate"] = {
            "passed": gate["passed"],
            "flag": gate.get("flag"),
            "fraction_graphs_at_least_floor_any_probe":
                gate["fraction_graphs_at_least_floor_any_probe"],
        }
        C.write_json(C.DATA / "cache_manifest.json", manifest)
        stage["cache_manifest"] = manifest
        C.log(f"null gate: {gate['flag'] or 'PASS'}; "
              f"frac graphs {gate['fraction_graphs_at_least_floor_any_probe']:.4f}")
    else:
        stage["null_gate"] = {"passed": None, "skipped": True}

    stage["timings_seconds"] = timings
    stage["total_seconds"] = time.perf_counter() - t_start
    stage["budget"] = {
        "cpu_prepare_seconds": stage["total_seconds"],
        "target_minutes": C.BUDGET["cpu_prepare_target_minutes"],
        "hard_minutes": C.BUDGET["cpu_prepare_hard_minutes"],
        "within_target": stage["total_seconds"] <= 60 * C.BUDGET["cpu_prepare_target_minutes"],
        "within_hard": stage["total_seconds"] <= 60 * C.BUDGET["cpu_prepare_hard_minutes"],
    }
    C.write_json(C.ANALYSIS / "stage0.json", stage)
    C.log(f"stage 0 finished in {stage['total_seconds'] / 60:.2f} min")
    return stage


def _write_coverage_csv(split_report: Mapping[str, Any]) -> None:
    keys = ["split", "row", "row_id", "n_atoms", "n_bonds", "n_instances",
            "n_nonzero_entries", "n_nonzero_rows", "cover_instances",
            "residual_nodes", "residual_bonds", "baseline_bytes", "cover_bytes",
            "atom_covered_any", "atom_covered_nonsingle", "bond_covered_any",
            "bond_covered_nonsingle"]
    lines = [",".join(keys)]
    for split in ("train", "valid"):
        for row in split_report[split]["per_graph"]:
            lines.append(",".join([split] + [str(row.get(key, "")) for key in keys[1:]]))
    C.atomic_write_text(C.ANALYSIS / "coverage_per_graph.csv", "\n".join(lines) + "\n")
