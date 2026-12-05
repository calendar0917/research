"""Cross-split necessity verdict and recovery descriptor."""

from __future__ import annotations

import numpy as np

import aud_common as A


def run() -> dict:
    rows = {sp: A.read_json(A.ANALYSIS / f"necessity_{sp}.json") for sp in A.SPLITS}
    h = np.asarray([rows[sp]["harm_retrain"] for sp in A.SPLITS], np.float64)
    s = np.asarray([rows[sp]["specificity"] for sp in A.SPLITS], np.float64)
    frozen = np.asarray([rows[sp]["harm_frozen"] for sp in A.SPLITS], np.float64)
    both_positive = bool(np.all(h > 0) and np.all(s > 0))
    mean_h = float(h.mean())
    mean_s = float(s.mean())
    passed = bool(both_positive and mean_h >= A.GATE_THRESHOLD and mean_s >= A.GATE_THRESHOLD)
    adaptation = bool(float(frozen.mean()) > 0.05 and mean_h < 0.005)
    body = {
        "schema": "dsna-necessity-gate-v1", "round": A.ROUND_ID,
        "config_sha256": A.CONFIG_SHA256,
        "per_split": {sp: {"harm_retrain": float(rows[sp]["harm_retrain"]),
                            "specificity": float(rows[sp]["specificity"]),
                            "harm_frozen": float(rows[sp]["harm_frozen"]),
                            "harm_retrain_over_frozen": float(rows[sp]["harm_retrain"] /
                                                             rows[sp]["harm_frozen"]),
                            "recovery_fraction": float(1.0 - rows[sp]["harm_retrain"] /
                                                       rows[sp]["harm_frozen"])}
                      for sp in A.SPLITS},
        "mean_harm_retrain": mean_h, "mean_specificity": mean_s,
        "mean_harm_frozen": float(frozen.mean()),
        "mean_recovery_fraction": float(1.0 - mean_h / float(frozen.mean())),
        "both_splits_positive": both_positive,
        "mean_threshold": A.GATE_THRESHOLD,
        "retrained_necessity_signal": passed,
        "adaptation_recovers_removal": adaptation,
        "verdict": "RETRAINED_NECESSITY_SIGNAL" if passed else "NOT_ESTABLISHED",
        "descriptor_note": "adaptation_recovers_removal requires mean harm_retrain < 0.005 "
                           "and mean frozen harm > 0.05; the label is descriptive, not a gate",
        "utc": A.utcnow(),
    }
    A.write_json(A.ANALYSIS / "necessity_gate.json", body)
    A.log(f"gate: harm={mean_h:.4f} spec={mean_s:.4f} both_pos={both_positive} "
          f"necessity={passed} adaptation={adaptation}")
    return body


if __name__ == "__main__":
    run()
