"""The two required positive controls of this round (CPU, no training).

* the two encoders inherit the historical initial states bit-for-bit;
* the two common readers start bit-identical;
* a random native Gx ``DenseHead`` and a random native LCRC ``f``/``rho`` pair are
  exactly representable by the common readout in eval mode.

The witness constructors are used *only* here and in ``cbr_checks``; they never
initialise a formal training arm.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

CODE = Path(__file__).resolve().parents[1] / "code"
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))

import cbr_checks as K  # noqa: E402
import cbr_common as C  # noqa: E402
import cbr_data as D  # noqa: E402
import cbr_models as M  # noqa: E402


@pytest.fixture(scope="module")
def bundle():
    return D.bundle(verify=False)


@pytest.fixture(scope="module")
def arms(bundle):
    return M.build_arms(bundle)


def test_encoder_inheritance_and_reader_identity(bundle, arms):
    c1 = M.c1_canonical_state(bundle.spec, bundle.norm)
    counts = M.historical_category_counts(bundle.payload)
    gx = M.historical_gx_state(bundle.spec, bundle.norm, counts)["gx"]
    assert C.sha256_state(c1) == K.HIST_INIT["c1"]
    assert C.sha256_state(gx) == K.HIST_INIT["gx"]
    l_enc = M.encoder_state(arms["L-COMMON"])
    for key, value in c1.items():
        if key.startswith(("atom_encoder.", "bond_encoder.", "local.")) or key in (
            "global_mean", "global_scale", "scalar_mean", "scalar_scale"
        ):
            assert key in l_enc and l_enc[key].equal(value), key
    gx_enc = M.encoder_state(arms["GX-COMMON"])
    for key, value in gx.items():
        if key.startswith("trunk."):
            assert key[6:] in gx_enc and gx_enc[key[6:]].equal(value), key
    assert C.sha256_state(M.reader_state(arms["L-COMMON"])) == C.sha256_state(M.reader_state(arms["GX-COMMON"]))
    for name in C.ARMS:
        report = M.parameter_report(arms[name])
        assert report["encoder_params"] == C.ENCODER_PARAMS[name]
        assert report["reader_params"] == C.READER_PARAMS
        assert report["n_parameters"] == C.TOTAL_PARAMS_REFERENCE[name]


def test_witness_gx_native(bundle, arms):
    result = K.witness_gx(bundle, arms)
    assert result["pass"], result


def test_witness_lcrc_native(bundle, arms):
    fresh = M.build_arms(bundle)  # the Gx witness overwrites its reader
    result = K.witness_lcrc(bundle, fresh)
    assert result["pass"], result
