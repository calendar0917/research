import itertools
import numpy as np

import srr_response as R


def test_v_null_matches_explicit_matrix_and_permutation_expectation():
    rng = np.random.default_rng(3)
    x = rng.integers(0, 4, size=(7, 5)).astype(np.int64)
    cats = np.asarray([0, 0, 0, 1, 1, 2, 2])
    a = rng.normal(size=(5, 4))
    cb = np.zeros((3, 5)); cd = np.zeros((3, 5)); cn = np.bincount(cats, minlength=3)
    for c in range(3):
        rows = x[cats == c]
        cb[c] = rows.sum(0); cd[c] = (rows * rows).sum(0)
    v = R.v_null_from_stats(cb, cd, cn, a, x.shape[0])
    b = R.b_null_matrix(cb, cd, cn)
    assert np.allclose(v, np.diag(a.T @ b @ a) / x.shape[0], atol=1e-12)
    # enumerate the exact independent within-category column permutations
    choices = []
    for c in range(3):
        idx = np.where(cats == c)[0]
        rows = x[idx]
        opts = [list(itertools.permutations(rows[:, j].tolist())) for j in range(5)]
        here = []
        for combo in itertools.product(*opts):
            new = np.zeros_like(rows)
            for j, col in enumerate(combo):
                new[:, j] = col
            here.append((idx, new))
        choices.append(here)
    total = np.zeros((5, 5)); count = 0
    for left in choices[0]:
        for mid in choices[1]:
            for right in choices[2]:
                xx = x.copy()
                for idx, new in (left, mid, right):
                    xx[idx] = new
                total += xx.T @ xx
                count += 1
    assert np.allclose(total / count, b, atol=1e-12)


def test_synthetic_organisation_control():
    a = np.asarray([[0.5, -0.3, 0.2, 0.1], [0.2, 0.7, -0.4, 0.3]])
    x1 = np.asarray([[1, 1], [0, 0]], np.int64)
    x2 = np.asarray([[1, 0], [0, 1]], np.int64)
    n = 2
    v1 = np.mean((x1 @ a) ** 2, 0); v2 = np.mean((x2 @ a) ** 2, 0)
    assert np.allclose(x1.sum(0), x2.sum(0))
    assert not np.allclose(v1, v2)
    vn1 = R.v_null_from_stats(np.asarray([x1.sum(0)]), np.asarray([(x1 * x1).sum(0)]),
                              np.asarray([n]), a, n)
    vn2 = R.v_null_from_stats(np.asarray([x2.sum(0)]), np.asarray([(x2 * x2).sum(0)]),
                              np.asarray([n]), a, n)
    assert np.allclose(vn1, vn2)
    assert np.allclose(np.mean((x1[::-1] @ a) ** 2, 0), v1)
    assert np.allclose(np.mean((x2[::-1] @ a) ** 2, 0), v2)
