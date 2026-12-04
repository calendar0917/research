"""Sequential batch driver: one GPU, one list of arms.

Each arm writes its own ``results/<split>/<mode>/<arm>_s<seed>`` directory; the
batch appends a line to ``analysis/batch_<tag>.jsonl`` after every arm so an
interrupted session can be resumed by skipping completed arms.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import rs_common as C
import rs_train as T


def run_batch(*, split: str, mode: str, arms: list[str], seed: int, tag: str,
              epochs: int, fit_fraction: float, early_stop: bool,
              mode_label: str | None = None, stop_at: int | None = None) -> dict:
    root = C.RESULTS / split / mode
    ledger = C.ANALYSIS / f"batch_{tag}.jsonl"
    ledger.parent.mkdir(parents=True, exist_ok=True)
    summary = {"tag": tag, "split": split, "mode": mode, "runs": [],
               "started_at": C.utcnow()}
    for spec in arms:
        arm, _, per_arm_stop = spec.partition("@")
        arm_stop = int(per_arm_stop) if per_arm_stop else stop_at
        suffix = "" if fit_fraction >= 1.0 else f"_frac{int(round(fit_fraction * 100))}"
        out_dir = root / f"{arm}_s{seed}{suffix}"
        if (out_dir / "run.json").is_file():
            C.log(f"{arm}: already complete, skipping")
            summary["runs"].append({"arm": arm, "status": "skipped_existing"})
            continue
        t = time.perf_counter()
        try:
            res = T.train(split=split, mode=mode, arm=arm, seed=seed,
                          out_dir=out_dir, fit_fraction=fit_fraction,
                          epochs=epochs, early_stop=early_stop,
                          mode_label=mode_label, stop_at=arm_stop)
            rec = {"arm": arm, "status": "ok", "out": str(out_dir),
                   "stop_at": arm_stop,
                   "best_epoch": res["best"]["epoch"],
                   "best_dev": res["best"]["dev_rmse_raw"],
                   "final_dev": res["final"]["dev_rmse_raw"],
                   "epochs": res["epochs_run"],
                   "seconds": time.perf_counter() - t}
        except Exception as exc:  # noqa: BLE001 - keep the batch alive
            C.log(f"{arm}: FAILED {type(exc).__name__}: {exc}")
            rec = {"arm": arm, "status": "failed", "error": f"{type(exc).__name__}: {exc}",
                   "seconds": time.perf_counter() - t}
        with ledger.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(rec) + "\n")
        summary["runs"].append(rec)
    summary["finished_at"] = C.utcnow()
    C.write_json(C.ANALYSIS / f"batch_{tag}.json", summary)
    C.log("batch complete: " + json.dumps(summary["runs"]))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", required=True)
    parser.add_argument("--mode", default="CORE")
    parser.add_argument("--arms", required=True)
    parser.add_argument("--seed", type=int, default=C.SEED)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--epochs", type=int, default=C.EPOCHS)
    parser.add_argument("--fit-fraction", type=float, default=1.0)
    parser.add_argument("--no-early-stop", action="store_true")
    parser.add_argument("--mode-label", default=None)
    parser.add_argument("--stop-at", type=int, default=None)
    args = parser.parse_args()
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    run_batch(split=args.split, mode=args.mode, arms=arms, seed=args.seed,
              tag=args.tag, epochs=args.epochs,
              fit_fraction=args.fit_fraction,
              early_stop=not args.no_early_stop,
              mode_label=args.mode_label, stop_at=args.stop_at)


if __name__ == "__main__":
    main()
