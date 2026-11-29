"""Kernel/ridge engine shared by Phases C, D and E.

Every model here is an additive (or additive + fixed cross-product) ridge on a fixed
univariate basis built from training rows only.  The intercept is never penalised.
Targets are always passed as full-length vectors and indexed by ``fit_rows``.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ask_common as A  # noqa: E402

Q4 = [0.25, 0.50, 0.75, 0.90]
Q16 = [j / 17.0 for j in range(1, 17)]
KNOT_QUANTILES = {"ADD-4": Q4, "ADD-16": Q16}


def cross_kernel(Za: np.ndarray, Zb: np.ndarray) -> np.ndarray:
    """Gram of all off-diagonal column products ``z_s z_t, s < t``."""
    a = Za @ Zb.T
    b = (Za ** 2) @ (Zb ** 2).T
    return 0.5 * (a ** 2 - b)


def explicit_cross_kernel(Za: np.ndarray, Zb: np.ndarray, cols: np.ndarray | None = None) -> np.ndarray:
    """Explicit ``s < t`` product design; only for small verification problems."""
    if cols is None:
        cols = np.arange(Za.shape[1])
    Aa = Za[:, cols]
    Bb = Zb[:, cols]
    pairs = [(s, t) for s in range(len(cols)) for t in range(s + 1, len(cols))]
    Fa = np.stack([Aa[:, s] * Aa[:, t] for s, t in pairs], axis=1)
    Fb = np.stack([Bb[:, s] * Bb[:, t] for s, t in pairs], axis=1)
    return Fa @ Fb.T


@dataclass
class KernelModel:
    """Additive (or additive + cross-product) kernel ridge on one training row set."""

    name: str
    fit_rows: np.ndarray
    spec: A.BasisSpec
    K: np.ndarray
    w: np.ndarray
    V: np.ndarray
    z_rms: np.ndarray | None = None
    trace_add: float = 1.0
    trace_cross: float = 1.0
    cross_col_mean: np.ndarray | None = None
    spectrum: dict = field(default_factory=dict)

    @property
    def joint(self) -> bool:
        return bool(self.spectrum.get("joint", False))

    @classmethod
    def build(cls, name: str, fit_rows: np.ndarray, X: np.ndarray,
              joint: bool = False) -> "KernelModel":
        fit_rows = np.asarray(fit_rows, dtype=np.int64)
        Xtr = X[fit_rows]
        base = name.replace("+JOINT", "")
        spec = A.make_basis(Xtr, KNOT_QUANTILES[base], base, scale_by_rms=True)
        K_raw = A.kernel_chunks(spec, fit_rows, X=X, chunk=200)
        Kc = A.center_kernel(K_raw)
        del K_raw
        trace_add = float(np.trace(Kc))
        z_rms = None
        cross_col_mean = None
        trace_cross = 1.0
        if joint:
            z_rms = np.sqrt(np.mean(Xtr ** 2, axis=0))
            z_rms = np.where(z_rms > 0, z_rms, 1.0)
            Ztr = Xtr / z_rms
            K_cross = cross_kernel(Ztr, Ztr)
            cross_col_mean = K_cross.mean(axis=0)
            K_cross_c = A.center_kernel(K_cross)
            del K_cross
            trace_cross = float(np.trace(K_cross_c))
            K_c = Kc / trace_add + K_cross_c / trace_cross
            del K_cross_c
        else:
            K_c = Kc / trace_add
        w, V = A.eig_desc(K_c)
        spec_diag = {
            "model": name,
            "width": int(spec.width()),
            "n_train": int(fit_rows.size),
            "eig_max": float(w[0]) if w.size else 0.0,
            "eig_min_positive": float(w[w > 0].min()) if (w > 0).any() else None,
            "trace": float(np.trace(K_c)),
            "rank_1e-10": int(np.sum(w > max(w[0], 0) * 1e-10)),
            "rank_1e-8": int(np.sum(w > max(w[0], 0) * 1e-8)),
            "eig_quantiles": np.quantile(w, [0.0, 0.01, 0.05, 0.5, 0.95, 1.0]).tolist(),
            "negative_eigen_mass": float(-np.sum(w[w < 0])) if (w < 0).any() else 0.0,
            "trace_additive_centred": trace_add,
            "trace_cross_centred": trace_cross if joint else None,
            "joint": bool(joint),
            "z_rms_quantiles": (np.quantile(z_rms, [0.0, 0.5, 0.9, 1.0]).tolist()
                                if z_rms is not None else None),
        }
        return cls(name=name, fit_rows=fit_rows, spec=spec, K=K_c, w=w, V=V,
                   z_rms=z_rms, trace_add=trace_add, trace_cross=trace_cross,
                   cross_col_mean=cross_col_mean, spectrum=spec_diag)

    # -- ridge ---------------------------------------------------------------
    def lambda_for(self, df_target: float) -> float | None:
        return A.lambda_for_df(self.w, df_target)

    def solve(self, y_full: np.ndarray, lam: float) -> dict:
        ytr = np.asarray(y_full, dtype=np.float64)[self.fit_rows]
        sol = A.solve_alpha(self.K, ytr, lam, eig=(self.w, self.V))
        return {"alpha": sol["alpha"], "intercept": sol["intercept"],
                "df_actual": A.df_of(self.w, lam) if lam > 0 else float(sol["rank_used"]),
                "rank_used": sol["rank_used"], "lambda": float(lam)}

    def predict_from_solution(self, sol: dict, eval_rows: np.ndarray, X: np.ndarray,
                              chunk: int = 200) -> np.ndarray:
        out = A.predict_from_chunks(self.spec, self.fit_rows, eval_rows, sol["alpha"],
                                    0.0, X, chunk=chunk) / self.trace_add
        if self.joint:
            out = out + self._cross_part(sol["alpha"], eval_rows, X)
        return out + sol["intercept"]

    def predict(self, y_full: np.ndarray, eval_rows: np.ndarray, X: np.ndarray,
                lam: float, chunk: int = 200) -> tuple[np.ndarray, dict]:
        sol = self.solve(y_full, lam)
        return self.predict_from_solution(sol, eval_rows, X, chunk=chunk), sol

    def _cross_part(self, alpha: np.ndarray, eval_rows: np.ndarray, X: np.ndarray) -> np.ndarray:
        Ztr = X[self.fit_rows] / self.z_rms
        Ze = X[np.asarray(eval_rows, dtype=np.int64)] / self.z_rms
        n = self.fit_rows.size
        if Ze.shape[0] * n > 4_000_000:
            step = max(1, 4_000_000 // n)
            kc = np.empty((Ze.shape[0], n))
            for i in range(0, Ze.shape[0], step):
                j = min(i + step, Ze.shape[0])
                kc[i:j] = cross_kernel(Ze[i:j], Ztr)
        else:
            kc = cross_kernel(Ze, Ztr)
        return ((kc - self.cross_col_mean[None, :]) @ alpha) / self.trace_cross
