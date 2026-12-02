"""Short GPU smoke for every arm (protocol gate 18).

Runs one full epoch of the real recipe for each requested arm in a throw-away
directory, checks that the loss is finite, the checkpoint is written and the
deployment evaluation runs, then deletes nothing else.  Formal training always
rebuilds the model from the same frozen seed-0 initial state.
"""

from __future__ import annotations

import argparse
import shutil
import tempfile
from pathlib import Path

import numpy as np

import skf_common as S
import skf_train as T


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--arms", nargs="*", default=None)
    args = ap.parse_args(argv)
    arms = args.arms or list(T.ARMS)
    out = {}
    for arm in arms:
        tmp = Path(tempfile.mkdtemp(prefix=f"smoke_{arm.lower()}_"))
        try:
            res = T.run_arm(arm, epochs=1, device=args.device, out_dir=tmp, resume=False)
            ok = (np.isfinite(res["best_valid"]) and res["global_step"] == S.ZINC_STEPS_PER_EPOCH
                  and (tmp / "resumable.pt").exists() and res["epochs_completed"] == 1)
            out[arm] = {"status": "PASS" if ok else "FAIL",
                        "valid_mae": res["best_valid"],
                        "global_step": res["global_step"],
                        "parameters_theta": res["parameters_theta"],
                        "parameters_state": res["parameters_state"],
                        "parameters_coupling": res["parameters_coupling"],
                        "deployment_parameter_count": res["deployment_parameter_count"],
                        "init_state_sha256": res["init_state_sha256"]}
            S.log(f"[smoke] {arm}: {out[arm]['status']} valid {res['best_valid']:.5f}")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    S.write_json(S.ANALYSIS / "smoke.json", out)
    failed = [a for a, v in out.items() if v["status"] != "PASS"]
    print("smoke failed:", failed if failed else "none")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
