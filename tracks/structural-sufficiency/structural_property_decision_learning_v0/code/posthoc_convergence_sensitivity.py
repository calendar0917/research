"""Post-hoc reporting/diagnostic step (run from code/, after spdl_run.py).

Does not refit any formal model and does not change the frozen predictions.
"""
"""Post-hoc optimisation-sensitivity diagnostic (NOT the frozen primary result)."""
import json, sys, time
import numpy as np
import scipy.sparse as sp
sys.path.insert(0, '.')
import spdl_common as C, spdl_models as M, spdl_analyze as A

d = np.load(C.DESIGN_CACHE)
X = sp.csr_matrix((d['X_data'], d['X_indices'], d['X_indptr']), shape=tuple(d['X_shape']))
y = np.asarray(d['y'], dtype=np.float64)
is_train = np.asarray(d['is_train'], dtype=bool)
train_rows, valid_rows = np.flatnonzero(is_train), np.flatnonzero(~is_train)
ctx = M.FitContext(X, y, train_rows, 'official_train')
ctx.set_kappa = None
params = np.load(C.ANALYSIS / 'model_params.npz')
info = C.read_json(C.ANALYSIS / 'model_info.json')
frozen = {a: float(json.loads(json.dumps(info))['selection']['arms'][a]['scan'][0]['check_rmse'])
          for a in ()}  # placeholder
pred = np.load(C.ANALYSIS / 'predictions.npz')
yv = y[valid_rows]
out = {"status": "post-hoc diagnostic; frozen predictions are unchanged",
       "purpose": ("does the reported V/F difference survive a tighter optimisation of the same "
                   "convex objective on the same data?"), "arms": {}}
for arm, lam in (("V", info['selection']['arms']['V']['selected_lambda']),
                 ("F", info['selection']['arms']['F']['selected_lambda'])):
    mdl = M.DecisionModel(arm, X.shape[1], lam)
    W0 = np.asarray(params[f'W_{arm}'])
    theta = mdl.pack(W0)
    f0, _ = mdl.loss_grad(theta, ctx.X[train_rows], ctx.Cmat, ctx.b(train_rows))
    t0 = time.perf_counter()
    total = 0.0
    for k in range(4):
        mdl.fit(ctx, train_rows, theta0=theta, maxiter=1500, gtol=1e-7, ftol=0.0)
        total += mdl.info['seconds']
        theta = mdl.theta
        if mdl.info['projected_gradient_inf'] < 1e-6:
            break
    mdl.set_kappa(ctx.kappa)
    H = mdl.H(ctx.X[valid_rows], ctx.Cmat)
    yhat = M.survival_integral(H, ctx)
    Hk = mdl.H(ctx.X[valid_rows], ctx.Ck)
    zr, rinfo = M.root_piecewise_linear(Hk, ctx.kappa)
    yroot = ctx.mu + ctx.sigma * zr
    rmse = lambda p: float(np.sqrt(np.mean((p - yv) ** 2)))
    out["arms"][arm] = {
        "lambda": lam, "objective_at_frozen_params": float(f0),
        "objective_after": mdl.info['objective'],
        "projected_gradient_inf_after": mdl.info['projected_gradient_inf'],
        "restarts": k + 1, "nit_last": mdl.info['nit'], "nfev_last": mdl.info['nfev'],
        "seconds": round(total, 1),
        "valid_rmse_frozen": rmse(pred[f'{arm}_valid_mean']),
        "valid_rmse_reoptimised": rmse(yhat),
        "delta_rmse": rmse(yhat) - rmse(pred[f'{arm}_valid_mean']),
        "valid_root_mae_frozen": float(np.mean(np.abs(pred[f'{arm}_valid_root'] - yv))),
        "valid_root_mae_reoptimised": float(np.mean(np.abs(yroot - yv))),
        "root_info": rinfo,
    }
    print(arm, {k: v for k, v in out["arms"][arm].items() if k != 'root_info'}, flush=True)
a, b = out["arms"]["V"], out["arms"]["F"]
out["delta_rmse_V_minus_F_reoptimised"] = b["valid_rmse_reoptimised"] - a["valid_rmse_reoptimised"]
out["delta_rmse_V_minus_F_frozen"] = float(np.sqrt(np.mean((pred['V_valid_mean'] - yv) ** 2))
                                           - np.sqrt(np.mean((pred['F_valid_mean'] - yv) ** 2)))
out["conclusion"] = ("the V-F ordering is unchanged by tighter optimisation"
                     if (out["delta_rmse_V_minus_F_reoptimised"] > 0)
                     == (out["delta_rmse_V_minus_F_frozen"] > 0) else "ordering flips")
C.write_json(C.ANALYSIS / 'convergence_sensitivity.json', out)
print(json.dumps({k: v for k, v in out.items() if k != 'arms'}, indent=1))
