"""Post-hoc reporting/diagnostic step (run from code/, after spdl_run.py).

Does not refit any formal model and does not change the frozen predictions.
"""
import json, sys
import numpy as np
import scipy.sparse as sp
sys.path.insert(0, '.')
import spdl_common as C, spdl_lp as L, spdl_models as M, spdl_run as R

ver = C.read_json(C.ANALYSIS / 'verification.json')
ver['test_isolation'] = R.test_isolation_audit()
z = np.load(C.ANALYSIS / 'predictions.npz')
d = np.load(C.DESIGN_CACHE)
y = np.asarray(d['y'], dtype=np.float64)
is_train = np.asarray(d['is_train'], dtype=bool)
train_rows = np.flatnonzero(is_train)
valid_rows = np.flatnonzero(~is_train)
X = sp.csr_matrix((d['X_data'], d['X_indices'], d['X_indptr']), shape=tuple(d['X_shape']))
ctx = M.FitContext(X, y, train_rows, 'official_train')
ver['root_clamp'] = {a: M.root_clamp_fraction((z[f'{a}_valid_root'] - ctx.mu) / ctx.sigma, ctx)
                     for a in ('F', 'V')}
ver['root_clamp_note'] = "fraction of Valid roots clamped at a training-range endpoint (standardised units)"
ver['holds'] = bool(ver['synthetic_controls_all_pass']
                    and ver['test_isolation']['verdict'] == 'PASS'
                    and ver['gradient_check_full']['pass'])
C.write_json(C.ANALYSIS / 'verification.json', ver)

frozen = C.read_json(C.ANALYSIS / 'joint_certificates_frozen.json')
jc = C.read_json(C.ANALYSIS / 'joint_certificates.json')
rows = np.asarray(d['row_ids'], dtype=np.int64)
scaf = np.asarray(d['scaffolds']).astype(str)
summary = L.summarise_phase_b(frozen, y[valid_rows], rows[valid_rows], scaf[valid_rows])
jc['summary'] = summary
C.write_json(C.ANALYSIS / 'joint_certificates.json', jc)
print(json.dumps({k: v for k, v in summary.items() if k not in ('records', 'per_threshold')}, indent=1))
