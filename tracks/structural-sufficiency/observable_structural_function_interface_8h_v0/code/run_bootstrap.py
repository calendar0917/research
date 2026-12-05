"""One-shot CPU bootstrap: build caches, freeze the panel, run gates, screen the oracle."""

from __future__ import annotations

import json
import sys
import time

import osfi_common as C


def main() -> None:
    import run_prep
    import run_checks
    import run_oracle

    steps = {}
    t0 = time.time()
    for name, fn, argv in (("prep", run_prep.main, []),
                           ("checks", run_checks.main, []),
                           ("oracle", run_oracle.main, ["--stage", "monitor"])):
        t = time.time()
        old = sys.argv
        sys.argv = [name] + argv
        try:
            fn()
        finally:
            sys.argv = old
        steps[name] = round(time.time() - t, 1)
    freeze = C.read_json(C.ANALYSIS / "protocol_freeze.json")
    print(json.dumps({"steps_seconds": steps, "total": round(time.time() - t0, 1),
                      "panel_status": C.read_json(C.ANALYSIS / "panel_freeze.json").get("status"),
                      "k_ref_final": freeze["k_ref"],
                      "selected_space": freeze["selected_space"],
                      "verdict": freeze["verdict"]}, indent=1))


if __name__ == "__main__":
    main()
