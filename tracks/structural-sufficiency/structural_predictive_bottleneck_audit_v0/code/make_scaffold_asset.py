"""Build the frozen, label-free Murcko scaffold asset for all 4200 Lipo rows.

RDKit is only available in the local analysis environment, not in the GPU runtime.
This script computes the Bemis-Murcko scaffold (``includeChirality=False``) once and
writes ``configs/lipo_scaffolds.json``.  It then asserts that the result is
*identical* to the two independently produced, previously frozen 3360-row scaffold
maps in the repository, so the asset is verified, not assumed.

Row 0..4199 only; no label is read.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import spba_common as C

TARGET = C.CONFIGS / "lipo_scaffolds.json"


def main() -> None:
    from rdkit import Chem, RDLogger
    from rdkit.Chem.Scaffolds import MurckoScaffold

    RDLogger.DisableLog("rdApp.*")
    lip = C.lipo()
    out: dict[str, str] = {}
    for i, smi in enumerate(lip.smiles):
        mol = Chem.MolFromSmiles(smi)
        scaf = (MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
                if mol is not None else "")
        # frozen convention: an acyclic molecule is keyed by its own SMILES
        out[str(i)] = scaf if scaf else ("__ACYCLIC__" + str(smi))
    # independent verification against the two frozen 3360-row maps
    checks = {}
    for name, path in (
        ("D0", C.SS / "acra_relation_generalization_pilot_v1" / "data"
         / "split_train_sub_dev.json"),
        ("D1", C.SS / "structural_path_composition_route_v1" / "data"
         / "split_train_sub_dev_d1.json"),
    ):
        ref = C.read_json(path)["scaffold_by_row"]
        mism = [k for k, v in ref.items() if out.get(str(k)) != v]
        checks[name] = {"n": len(ref), "n_mismatch": len(mism),
                        "mismatch_examples": mism[:5],
                        "identical": len(mism) == 0}
        if mism:
            raise AssertionError(f"{name} scaffold map mismatch: {mism[:5]}")
    # internal_splits scaffold grouping is reproduced by the frozen asset
    payload = {
        "definition": "Bemis-Murcko scaffold, includeChirality=False, "
                      "acyclic molecule keyed by its own SMILES",
        "n_rows": int(lip.n),
        "labels_read": False,
        "scaffold_by_row": out,
        "verification": checks,
        "n_unique": int(len(set(out.values()))),
    }
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    TARGET.write_text(json.dumps(payload, indent=0, sort_keys=True) + "\n")
    print(json.dumps({"path": C.rel(TARGET), "sha256": C.sha256_file(TARGET),
                      "n_unique": payload["n_unique"], "checks": checks}, indent=1))


if __name__ == "__main__":
    main()
