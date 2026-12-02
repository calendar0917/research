"""Diagnostic: is the tiny BASE-vs-frozen difference run-to-run noise or code?

Runs the frozen LCRC loop and this round's BASE arm twice each (1 epoch) in one
process and reports per-run parameter/MAE differences.  Not part of the
protocol; used only to set a defensible tolerance for check 5.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import sc_common as S  # noqa: E402
import sc_train as SC  # noqa: E402
import lc_train as LT  # noqa: E402


def params(path) -> dict:
    return torch.load(Path(path) / "final_state.pt", map_location="cpu",
                      weights_only=False)["state_dict"]


def compare(a: dict, b: dict) -> dict:
    diffs = {k: float((a[k].float() - b[k].float()).abs().max()) for k in a}
    worst = max(diffs, key=diffs.get)
    return {"max_abs_param_diff": max(diffs.values()), "worst_param": worst,
            "bitwise_equal": all(torch.equal(a[k].float(), b[k].float()) for k in a)}


def main() -> int:
    dev = "cuda:0"
    S.LC.require_cuda(dev)
    root = Path("/tmp/sc_v0_diag")
    out = {}
    runs = {}
    for tag, fn in (("frozen1", lambda o: LT.train("A", 0, dev, epochs=1, out_dir=o, force=True)),
                    ("frozen2", lambda o: LT.train("A", 0, dev, epochs=1, out_dir=o, force=True)),
                    ("mine1", lambda o: SC.train("BASE", epochs=1, out_dir=o, force=True)),
                    ("mine2", lambda o: SC.train("BASE", epochs=1, out_dir=o, force=True))):
        runs[tag] = fn(root / tag)
        out[tag] = {"valid_mae": runs[tag]["curve"][0]["valid_mae"],
                    "online": runs[tag]["curve"][0]["online_train_mae"],
                    "param_sha": S.LC.C.state_hash(
                        type("M", (), {"state_dict": lambda _self: params(root / tag)})())}
    out["frozen_run_to_run"] = compare(params(root / "frozen1"), params(root / "frozen2"))
    out["mine_run_to_run"] = compare(params(root / "mine1"), params(root / "mine2"))
    out["frozen_vs_mine"] = compare(params(root / "frozen1"), params(root / "mine1"))
    import json
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
