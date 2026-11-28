"""Phase 1B — the matched 2x2 representation/readout experiment (plus SIZE-ONLY).

Scopes
------
main   : official Train rows, Train vocabulary, Train size statistics
check  : D_fit-only rows, D_fit vocabulary, D_fit preprocessing
fold{k}: fixed-horizon fold diagnostic on D_fit-vocabulary, train on the other two folds

Only official Valid selects a checkpoint (main/check).  Fold models use a fixed horizon
and never select on the held-out fold or D_check.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import skr_common as K


def arms_for(scope: str) -> list[str]:
    return list(K.ARMS)


def run_scope(dataset: str, scope: str, arms: list[str], epochs: int | None) -> None:
    ds = K.data(dataset, "main" if scope == "main" else "check")
    internal = K.internal()
    if scope == "main":
        fit = ds.rows["train"]
    elif scope == "check":
        fit = internal[f"{dataset}_fit"]
    else:
        raise ValueError(scope)
    out_root = K.RUNS / dataset / scope
    share: dict = {}
    for arm in arms:
        K.train_arm(dataset, scope, arm, fit, out_root / arm,
                    epochs=epochs, select_best=True,
                    fit_vocab_scope=("main" if scope == "main" else "check"),
                    share=share if arm.startswith("ADD") else None)


def run_fold(dataset: str, fold: int, arms: list[str], epochs: int | None) -> None:
    internal = K.internal()
    fit_all = internal[f"{dataset}_fit"]
    folds = internal[f"{dataset}_fold"]
    train = fit_all[folds != fold]
    hold = fit_all[folds == fold]
    share: dict = {}
    for arm in arms:
        K.train_arm(dataset, f"fold{fold}", arm, train,
                    K.RUNS / dataset / f"fold{fold}" / arm,
                    epochs=(K.FOLD_EPOCHS[dataset] if epochs is None else epochs),
                    select_best=False, holdout_rows=hold, holdout_label="holdout",
                    fit_vocab_scope="check",
                    share=share if arm.startswith("ADD") else None)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=("hiv", "lipo"), required=True)
    ap.add_argument("--scope", required=True,
                    choices=("main", "check", "fold0", "fold1", "fold2"))
    ap.add_argument("--arms", default="all")
    ap.add_argument("--epochs", type=int, default=None)
    args = ap.parse_args()
    if args.scope.startswith("fold"):
        arms = (["ADD-NORM", "ADD-RAW"] if args.arms == "all"
                else [a for a in args.arms.split(",") if a])
        run_fold(args.dataset, int(args.scope[-1]), arms, args.epochs)
    else:
        arms = (arms_for(args.scope) if args.arms == "all"
                else [a for a in args.arms.split(",") if a])
        run_scope(args.dataset, args.scope, arms, args.epochs)


if __name__ == "__main__":
    main()
