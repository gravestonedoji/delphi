"""FittedHMM fit-health check: a non-converged EM fit must be recorded on the
params, warn LOUDLY at FittedHMM construction, and stamp a banner into the
report when its health dict is passed along. Nothing here touches the answer
key, OracleFilter, scoring, or any defaults.
"""

from __future__ import annotations

import numpy as np
import pytest

from delphi.config import DEFAULT_CONFIG
from delphi.hmm import FittedHMM, fit_hmm
from delphi.report import build_report


def _fake_records(n: int = 8) -> list:
    rng = np.random.default_rng(0)
    return [{
        "step": i,
        "model_prob": 0.55,
        "p_true": 0.58,
        "realized_outcome": int(rng.integers(2)),
        "regime_index": 1,
        "regime_name": "bull",
        "next_jumped": False,
        "baselines": {"coin_flip": 0.5},
    } for i in range(n)]


def test_nonconverged_fit_warns_and_annotates_report():
    # iters=2 cannot meet the loglik tolerance (the first iteration's delta is
    # infinite by construction), so this fit is non-converged by force.
    rng = np.random.default_rng(7)
    rets = rng.normal(0.001, 0.02, 400)
    params = fit_hmm(rets, K=5, iters=2, restarts=1, seed=0)

    # 1) convergence status, iterations, final loglik recorded with the fit
    assert params.converged is False
    assert params.n_iter == 2
    assert np.isfinite(params.loglik)

    # 2) constructing the quant on a bad fit warns loudly in run output
    with pytest.warns(RuntimeWarning, match="fit-health check FAILED"):
        fitted = FittedHMM(params)
    assert fitted.health["ok"] is False
    assert fitted.health["converged"] is False
    assert any("did not converge" in w for w in fitted.health["warnings"])

    # 3) the warning surfaces in the report (text banner + summary dict)
    rep = build_report(_fake_records(), DEFAULT_CONFIG, fit_health=fitted.health)
    assert "FIT-HEALTH WARNING" in rep.text
    assert "did not converge" in rep.text
    assert rep.summary["fit_health"]["ok"] is False

    # and a report built the old way stays byte-for-byte free of the banner
    assert "FIT-HEALTH" not in build_report(_fake_records(), DEFAULT_CONFIG).text


if __name__ == "__main__":
    test_nonconverged_fit_warns_and_annotates_report()
    print("fit-health test PASS")
