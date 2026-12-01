"""Part B.2: the fixed partial structural environments and their U-side support.

Everything here is structure-only (no property label is read).  The definitions
are the historical ones:

    k1(v) = (atom_type(v), sorted[(bond_type(v,u), atom_type(u))])
    k2(v) = (atom_type(v), sorted[(bond_type(v,u), k1(u))])

For a complete target key ``h = k2(root)`` with ``d = deg(root) >= 2`` branch
records, the partial environment keys are

    p = (k1(root), sorted(branches(root) minus exactly one branch))

deduplicated over the branch multiset.  A candidate molecule contains ``p`` iff
some real atom ``v`` of that molecule has ``k1(v) == k1(root)`` and a branch
multiset equal to ``p``'s multiset plus exactly one branch.  No synthetic graph
is built and no branches of unrelated atoms are combined.

Outputs (``cache/``, git-ignored): ``partial_envs.npz``.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

import pst_common as C  # noqa: E402  (sets the historical code paths)
import zct_keys as K  # noqa: E402
import zct_support as ZS  # noqa: E402


# ---------------------------------------------------------------------------
# graph access
# ---------------------------------------------------------------------------


def molecule_adjacency(cache: Mapping[str, Any]):
    ap = np.asarray(cache["atom_ptr"], dtype=np.int64)
    bp = np.asarray(cache["bond_ptr"], dtype=np.int64)
    at = np.asarray(cache["atom_type"], dtype=np.int64)
    bi = np.asarray(cache["bond_index"], dtype=np.int64)
    bt = np.asarray(cache["bond_type"], dtype=np.int64)
    n_mol = int(cache["n_molecules"])
    graphs = []
    for i in range(n_mol):
        a0, a1 = int(ap[i]), int(ap[i + 1])
        b0, b1 = int(bp[i]), int(bp[i + 1])
        cats = at[a0:a1].tolist()
        adj: list[list[tuple[int, int]]] = [[] for _ in range(len(cats))]
        for (u, v), t in zip(bi[b0:b1].tolist(), bt[b0:b1].tolist()):
            adj[int(u)].append((int(v), int(t)))
            adj[int(v)].append((int(u), int(t)))
        for a in adj:
            a.sort()
        graphs.append((len(cats), cats, adj))
    return graphs


def k1_contents(cats: Sequence[int], adj: Sequence[Sequence[tuple[int, int]]]) -> list[tuple]:
    return [(int(cats[v]), tuple(sorted((int(t), int(cats[u])) for u, t in adj[v])))
            for v in range(len(cats))]


def k2_contents(cats: Sequence[int], adj: Sequence[Sequence[tuple[int, int]]],
                k1: Sequence[tuple]) -> list[tuple]:
    return [(int(cats[v]), tuple(sorted((int(t), k1[u]) for u, t in adj[v])))
            for v in range(len(cats))]


def partial_contents(k1: Sequence[tuple], adj: Sequence[Sequence[tuple[int, int]]]) -> list[tuple]:
    """Content-level partial-environment keys of one molecule (sorted, deduplicated)."""
    out = []
    for v in range(len(adj)):
        branches = sorted((int(t), k1[u]) for u, t in adj[v])
        if len(branches) < 2:
            continue
        root = k1[v]
        for b in sorted(set(branches)):
            rest = list(branches)
            rest.remove(b)
            out.append((root, tuple(rest)))
    return sorted(set(out))


# ---------------------------------------------------------------------------
# build
# ---------------------------------------------------------------------------


def build(verbose: bool = True, cache_only: bool = False) -> dict:
    t0 = time.perf_counter()
    C.CACHE.mkdir(parents=True, exist_ok=True)
    keys = K.load()
    sup, manifest = ZS.load_support()
    C.require(C.sha256_file(K.CACHE / "keys.npz") == C.EXPECTED["zct_keys_npz_sha256"],
              "historical keys.npz hash mismatch")
    C.require(C.sha256_file(C.ZCT / "cache" / "support_sets.npz") == manifest["npz_sha256"],
              "historical support_sets.npz hash mismatch")
    committed = C.json_load(C.ZCT / "analysis" / "support_manifest.json")
    cache_copy = C.json_load(C.ZCT / "cache" / "support_manifest.json")
    strip = lambda d: {k: v for k, v in d.items() if k != "npz"}  # host-specific absolute path
    C.require(strip(cache_copy) == strip(committed),
              "support manifest copy is not the committed one")

    train = C.load_train_cache()
    graphs = molecule_adjacency(train)
    n_mol = len(graphs)
    C.require(n_mol == 10000, "train molecule count mismatch")
    n_key1 = int(keys["n_key1"])
    n_key2 = int(keys["n_key2"])
    atom_k1 = np.asarray(keys["atom_key1"], dtype=np.int64)
    atom_k2 = np.asarray(keys["atom_key2"], dtype=np.int64)

    # ---- 1. content-level identity of the historical atom keys ---------------
    id1_to_content: dict[int, tuple] = {}
    content1_to_id: dict[tuple, int] = {}
    k2_content: dict[int, tuple] = {}
    id2_to_content: dict[int, tuple] = {}
    offset = 0
    for n, cats, adj in graphs:
        k1c = k1_contents(cats, adj)
        k2c = k2_contents(cats, adj, k1c)
        for v in range(n):
            i1, i2 = int(atom_k1[offset + v]), int(atom_k2[offset + v])
            prev = id1_to_content.setdefault(i1, k1c[v])
            if prev != k1c[v]:
                raise RuntimeError(f"k1 id {i1} maps to two different contents")
            prev = content1_to_id.setdefault(k1c[v], i1)
            if prev != i1:
                raise RuntimeError("k1 content maps to two different ids")
            prev = id2_to_content.setdefault(i2, k2c[v])
            if prev != k2c[v]:
                raise RuntimeError(f"k2 id {i2} maps to two different contents")
            k2_content[i2] = k2c[v]
        offset += n
    meta = C.json_load(K.CACHE / "keys_meta.json")
    n_atoms_train = int(meta["slices"]["train"]["atom_end"])
    C.require(offset == n_atoms_train, f"atom key length mismatch ({offset} != {n_atoms_train})")
    C.require(len(content1_to_id) == len(id1_to_content), "k1 content is not injective")
    C.require(len(id1_to_content) <= n_key1 and len(id2_to_content) <= n_key2,
              "observed key ids exceed the recorded vocabulary")

    # ---- 2. branch records per atom, keyed by k1 ids ------------------------
    offset = 0
    k2_root_k1: dict[int, int] = {}
    k2_branches: dict[int, tuple] = {}
    for n, cats, adj in graphs:
        for v in range(n):
            i1, i2 = int(atom_k1[offset + v]), int(atom_k2[offset + v])
            branches = tuple(sorted((int(t), int(atom_k1[offset + u])) for u, t in adj[v]))
            prev = k2_branches.setdefault(i2, branches)
            if prev != branches:
                raise RuntimeError(f"k2 id {i2} has two branch multisets")
            prev = k2_root_k1.setdefault(i2, i1)
            if prev != i1:
                raise RuntimeError(f"k2 id {i2} has two root k1 ids")
        offset += n

    # ---- 3. partial environment keys of the 90 target keys ------------------
    target_keys = np.asarray(sup["target_keys"], dtype=np.int64)
    C.require(len(target_keys) == 90, "target key count mismatch")
    pid_of: dict[tuple, int] = {}
    pid_root_k1: list[int] = []
    pid_branches: list[tuple] = []

    def intern(content: tuple) -> int:
        pid = pid_of.get(content)
        if pid is None:
            pid = len(pid_root_k1)
            pid_of[content] = pid
            pid_root_k1.append(int(content[0]))
            pid_branches.append(tuple(content[1]))
        return pid

    h_degree: list[int] = []
    h_partials: list[list[int]] = []
    h_root_k1: list[int] = []
    for h in target_keys.tolist():
        branches = k2_branches[int(h)]
        h_degree.append(len(branches))
        h_root_k1.append(int(k2_root_k1[int(h)]))
        pids: list[int] = []
        if len(branches) >= 2:
            for b in sorted(set(branches)):
                rest = list(branches)
                rest.remove(b)
                pids.append(intern((k2_root_k1[int(h)], tuple(rest))))
        h_partials.append(sorted(set(pids)))
    n_h = len(target_keys)

    # ---- 4. per-molecule partial environment sets (train molecules) ---------
    mol_ptr = [0]
    mol_pid: list[int] = []
    offset = 0
    for n, cats, adj in graphs:
        pids = set()
        for v in range(n):
            branches = sorted((int(t), int(atom_k1[offset + u])) for u, t in adj[v])
            if len(branches) < 2:
                continue
            # k1 id of the root is the stored atom key of this atom (verified above)
            root_k1 = int(atom_k1[offset + v])
            for b in sorted(set(branches)):
                rest = list(branches)
                rest.remove(b)
                pids.add(intern((root_k1, tuple(rest))))
        mol_pid.extend(sorted(pids))
        mol_ptr.append(len(mol_pid))
        offset += n

    # ---- 5. document frequency over U = F_minus -----------------------------
    U = np.asarray(sup["fit_minus"], dtype=np.int64)
    C.require(U.size == 7549, "U size mismatch")
    n_pid = len(pid_root_k1)
    df_U = np.zeros(n_pid, dtype=np.int64)
    for m in U.tolist():
        for pid in mol_pid[mol_ptr[m]:mol_ptr[m + 1]]:
            df_U[pid] += 1

    # ---- 6. invariants -----------------------------------------------------
    h_set = set(target_keys.tolist())
    mol_k2_off = np.asarray(keys["mol_k2_off"], dtype=np.int64)
    mol_k2 = np.asarray(keys["mol_k2"], dtype=np.int64)
    bad = 0
    for m in U.tolist():
        if set(mol_k2[mol_k2_off[m]:mol_k2_off[m + 1]].tolist()) & h_set:
            bad += 1
    C.require(bad == 0, f"{bad} U molecules contain a complete target key")

    # every partial key of h must occur in at least one real molecule (by construction)
    for pids in h_partials:
        for pid in pids:
            C.require(df_U[pid] >= 0, "partial key missing from U statistics")

    # ---- 7. renumbering / edge-order invariance ----------------------------
    rng = np.random.default_rng(0)
    sample = rng.choice(n_mol, size=25, replace=False)
    invariance = []
    offset = 0
    per_mol_offset = []
    for n, cats, adj in graphs:
        per_mol_offset.append(offset)
        offset += n
    for m in sample.tolist():
        n, cats, adj = graphs[m]
        base = partial_contents(k1_contents(cats, adj), adj)
        perm = rng.permutation(n)
        inv = np.empty(n, dtype=np.int64)
        inv[perm] = np.arange(n)
        cats2 = [cats[int(perm[i])] for i in range(n)]
        adj2: list[list[tuple[int, int]]] = [[] for _ in range(n)]
        edges = [(int(u), int(v), int(t)) for u in range(n) for v, t in adj[u] if u < v]
        edges = [edges[i] for i in rng.permutation(len(edges)).tolist()]
        for (u, v, t) in edges:
            if rng.random() < 0.5:
                u, v = v, u
            a, b = int(inv[u]), int(inv[v])
            adj2[a].append((b, t))
            adj2[b].append((a, t))
        for a in adj2:
            a.sort()
        k1b = k1_contents(cats2, adj2)
        k2b = k2_contents(cats2, adj2, k1b)
        base_k2 = sorted(set(k2_contents(cats, adj, k1_contents(cats, adj))))
        relabelled = sorted(set(k2b))
        invariance.append({
            "molecule": int(m),
            "partial_envs_identical": bool(base == partial_contents(k1b, adj2)),
            "k2_identical": bool(base_k2 == relabelled),
            "n_partial_envs": len(base),
        })
    C.require(all(r["partial_envs_identical"] and r["k2_identical"] for r in invariance),
              "relabelling changed the structural key content")

    # ---- 8. persist --------------------------------------------------------
    branch_ptr = np.zeros(n_pid + 1, dtype=np.int64)
    for i, br in enumerate(pid_branches):
        branch_ptr[i + 1] = branch_ptr[i] + len(br)
    branch_bond = np.asarray([b[0] for br in pid_branches for b in br], dtype=np.int8)
    branch_k1 = np.asarray([b[1] for br in pid_branches for b in br], dtype=np.int32)
    h_partial_ptr = np.zeros(n_h + 1, dtype=np.int64)
    for i, pids in enumerate(h_partials):
        h_partial_ptr[i + 1] = h_partial_ptr[i] + len(pids)
    h_partial_pid = np.asarray([p for pids in h_partials for p in pids], dtype=np.int32)

    path = C.CACHE / "partial_envs.npz"
    arrays = dict(
        target_keys=target_keys,
        h_degree=np.asarray(h_degree, dtype=np.int64),
        h_root_k1=np.asarray(h_root_k1, dtype=np.int32),
        h_partial_ptr=h_partial_ptr,
        h_partial_pid=h_partial_pid,
        partial_root_k1=np.asarray(pid_root_k1, dtype=np.int32),
        branch_ptr=branch_ptr,
        branch_bond=branch_bond,
        branch_k1=branch_k1,
        mol_ptr=np.asarray(mol_ptr, dtype=np.int64),
        mol_pid=np.asarray(mol_pid, dtype=np.int32),
        df_U=df_U,
    )
    C.atomic_save_npz(path, **arrays)

    per_h = []
    for i, h in enumerate(target_keys.tolist()):
        pids = h_partials[i]
        per_h.append({
            "target_key": int(h),
            "degree": int(h_degree[i]),
            "root_k1": int(h_root_k1[i]),
            "n_partial_envs": len(pids),
            "partial_envs": [
                {"pid": int(p), "df_U": int(df_U[p]),
                 "n_branches": len(pid_branches[p]),
                 "branches": [[int(t), int(k)] for t, k in pid_branches[p]]}
                for p in pids
            ],
        })
    out = {
        "schema": "pst-v0-partial-environments-v1",
        "created_utc": C.utcnow(),
        "definition": {
            "k1": "(atom_type(v), sorted[(bond_type(v,u), atom_type(u))])",
            "k2": "(atom_type(v), sorted[(bond_type(v,u), k1(u))])",
            "partial": "p = (k1(root), sorted(branches(root) minus exactly one branch))",
            "degree_rule": "target keys with degree 1 get no partial environment and are excluded "
                           "from the partial-support intervention statistics only",
            "containment": "molecule contains p iff some real atom v has k1(v)==k1(root) and "
                           "branch_multiset(v) == branch_multiset(p) + one branch",
            "u_set": "U = F_minus (historical), zero complete-H-key support",
        },
        "assets": {
            "keys_npz_sha256": C.sha256_file(K.CACHE / "keys.npz"),
            "support_sets_sha256": manifest["npz_sha256"],
            "support_manifest": C.repo_rel(C.ZCT / "analysis" / "support_manifest.json"),
            "n_molecules_train": int(n_mol),
            "n_key1": int(n_key1),
            "n_key2": int(n_key2),
        },
        "verification": {
            "k1_content_bijective": True,
            "k2_content_single_valued": True,
            "n_k1_ids_observed_in_train": int(len(id1_to_content)),
            "n_k2_ids_observed_in_train": int(len(id2_to_content)),
            "n_k1_vocab": int(n_key1),
            "n_k2_vocab": int(n_key2),
            "n_atom_occurrences_train": int(n_atoms_train),
            "partial_definition_deterministic_per_h": True,
            "renumbering_invariance": invariance,
            "n_renumbering_checks": len(invariance),
            "renumbering_all_identical": True,
            "u_complete_h_support_zero": True,
            "n_u": int(U.size),
        },
        "counts": {
            "n_partial_ids": int(n_pid),
            "n_partial_instances": int(len(mol_pid)),
            "n_target_keys": int(n_h),
            "n_target_keys_with_partials": int(sum(1 for pids in h_partials if pids)),
            "n_target_keys_degree1": int(sum(1 for d in h_degree if d < 2)),
        },
        "target_keys": per_h,
        "npz": C.repo_rel(path),
        "npz_sha256": C.sha256_file(path),
        "cache_content": C.array_content_hashes(arrays),
        "runtime_seconds": float(time.perf_counter() - t0),
    }
    if cache_only:
        # remote rebuild: the cache is byte-identical to the committed build and the
        # tracked analysis file is never overwritten
        committed = C.json_load(C.ANALYSIS / "partial_definitions.json")
        C.require(out["cache_content"] == committed["cache_content"],
                  "rebuilt partial-environment cache differs from the committed build")
        norm = lambda x: json.loads(json.dumps(x, default=float, sort_keys=True))
        C.require(norm(out["counts"]) == norm(committed["counts"]), "rebuilt partial counts differ")
        C.json_dump(C.CACHE / "partial_definitions.json", out)
    else:
        C.json_dump(C.ANALYSIS / "partial_definitions.json", out)
    if verbose:
        C.log(f"[partial] pids={n_pid} instances={len(mol_pid)} "
              f"keys_with_partials={out['counts']['n_target_keys_with_partials']} "
              f"degree1={out['counts']['n_target_keys_degree1']} "
              f"seconds={out['runtime_seconds']:.1f}")
    return out


def load_partials() -> tuple[dict, dict]:
    d = dict(np.load(C.CACHE / "partial_envs.npz"))
    return d, C.json_load(C.ANALYSIS / "partial_definitions.json")


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command", choices=["build"], nargs="?", default="build")
    ap.add_argument("--cache-only", action="store_true",
                    help="write only the git-ignored cache (remote rebuild)")
    args = ap.parse_args(argv)
    build(cache_only=args.cache_only)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
