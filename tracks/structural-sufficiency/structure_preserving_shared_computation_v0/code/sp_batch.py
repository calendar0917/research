"""Sequential batch driver for one GPU pool (resumable through the ledger)."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import sp_common as C
import sp_train as T


def run_legacy(name: str, split: str, out_dir: Path) -> dict:
    """The historical sparse arm, executed by the historical code (read-only)."""
    import rs_train as RT

    summary = RT.train(split=split, mode="ALL", arm="SHARE-LIN-REAL", seed=C.SEED,
                       out_dir=out_dir, early_stop=True, log_every=20,
                       mode_label="p0_LEGACY-EXACT")
    summary["name"] = name
    return summary


def run_batch(config_path: Path) -> dict:
    cfg = C.read_json(config_path)
    tag = str(cfg["tag"])
    ledger = C.ANALYSIS / f"batch_{tag}.jsonl"
    ledger.parent.mkdir(parents=True, exist_ok=True)
    summary = {"tag": tag, "config": str(config_path), "runs": [],
               "started_at": C.utcnow(), "git": C.git_state(),
               "environment": C.environment()}
    for spec in cfg["runs"]:
        name = spec["name"]
        out_dir = C.RESULTS / name
        if (out_dir / "run.json").is_file():
            C.log(f"{name}: already complete, skipping")
            summary["runs"].append({"name": name, "status": "skipped_existing"})
            continue
        t = time.perf_counter()
        try:
            if spec["arm"] == "LEGACY-EXACT":
                res = run_legacy(name, spec["split"], out_dir)
                C.write_json(out_dir / "run.json", {**res, "name": name})
                rec = {"name": name, "status": "ok", "out": str(out_dir),
                       "best_epoch": res["best"]["epoch"],
                       "best_dev": res["best"]["dev_rmse_raw"],
                       "epochs": res["epochs_run"],
                       "seconds": time.perf_counter() - t}
            else:
                res = T.train(split=spec["split"], name=name, spec=spec,
                              out_dir=out_dir, seed=int(spec.get("seed", C.SEED)),
                              early_stop=bool(spec.get("early_stop", True)),
                              stop_at=spec.get("stop_at"),
                              log_every=int(spec.get("log_every", 40)))
                rec = {"name": name, "status": "ok", "out": str(out_dir),
                       "best_epoch": res["best"]["epoch"],
                       "best_dev": res["best"]["dev_rmse_raw"],
                       "final_dev": res["final"]["dev_rmse_raw"],
                       "epochs": res["epochs_run"],
                       "gpu_hours": res["gpu_hours"],
                       "seconds": time.perf_counter() - t}
        except Exception as exc:  # noqa: BLE001 - keep the batch alive
            import traceback

            C.log(f"{name}: FAILED {type(exc).__name__}: {exc}")
            traceback.print_exc()
            rec = {"name": name, "status": "failed",
                   "error": f"{type(exc).__name__}: {exc}",
                   "seconds": time.perf_counter() - t}
        with ledger.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(rec) + "\n")
        summary["runs"].append(rec)
    summary["finished_at"] = C.utcnow()
    summary["total_gpu_hours"] = float(sum(r.get("gpu_hours", 0.0) for r in summary["runs"]))
    C.write_json(C.ANALYSIS / f"batch_{tag}.json", summary)
    C.log("batch complete: " + json.dumps(summary["runs"]))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    run_batch(Path(args.config))


if __name__ == "__main__":
    main()
