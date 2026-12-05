"""One-shot CPU bootstrap: build caches, freeze the panel, run gates, screen the oracle."""

from __future__ import annotations

import json
import sys
import time

import osfi_common as C


def verify_caches() -> dict:
    """Verify the shipped graph caches byte-for-byte against the frozen audit."""
    audit = C.read_json(C.ANALYSIS / "support_audit.json")
    out = {}
    for name, rec in (("lipo", audit["stages"]["lipo"]), ("zinc", audit["stages"]["zinc"]),
                      ("panel", audit["stages"]["panel"])):
        got = C.sha256_file(C.CACHE / f"{name}.pt")
        out[name] = {"sha256": got, "frozen": rec["cache_sha256"], "match": got == rec["cache_sha256"]}
    if not all(v["match"] for v in out.values()):
        raise RuntimeError(f"shipped cache identity mismatch: {out}")
    return out


def main() -> None:
    import sys

    import run_checks
    import run_oracle

    skip_prep = "--skip-prep" in sys.argv
    steps = {}
    t0 = time.time()
    plan = [] if skip_prep else [("prep", None, [])]
    plan += [("checks", run_checks.main, []), ("oracle", run_oracle.main, ["--stage", "monitor"])]
    cache_check = verify_caches() if skip_prep else None
    for name, fn, argv in plan:
        t = time.time()
        old = sys.argv
        sys.argv = [name] + argv
        try:
            if name == "prep":
                import run_prep
                run_prep.main()
            else:
                fn()
        finally:
            sys.argv = old
        steps[name] = round(time.time() - t, 1)
    freeze = C.read_json(C.ANALYSIS / "protocol_freeze.json")
    print(json.dumps({"steps_seconds": steps, "total": round(time.time() - t0, 1),
                      "cache_identity": cache_check,
                      "panel_status": C.read_json(C.ANALYSIS / "panel_freeze.json").get("status"),
                      "k_ref_final": freeze["k_ref"],
                      "selected_space": freeze["selected_space"],
                      "verdict": freeze["verdict"]}, indent=1))


if __name__ == "__main__":
    main()
