"""Component 2 — the answer key (spec section 4).

The single most correctness-critical file in Delphi. It exposes the EXACT,
closed-form probability that the next bar closes up, given the current hidden
regime. Everything downstream is graded against these numbers, so a bug here is
invisible later. The self-test in ``tests/test_answer_key.py`` is the gate.

Derivation (Merton jump-diffusion, one step):
  Given current regime ``i``, the next step first transitions to regime ``k``
  with probability ``T[i, k]``, then draws a log-return that is a mixture:
    - with prob (1 - lambda_k):  Normal(mu_k, sigma_k^2)            [no jump]
    - with prob lambda_k:        Normal(mu_k + mu_J, sigma_k^2 + sigma_J^2)
                                                                    [+ 1 jump]
  "Up" means next log-return >= 0 (tie_rule). For X ~ Normal(m, s^2),
    P(X >= 0) = Phi(m / s),
  so summing over destination regimes:

    p_true(i) = sum_k T[i,k] * [ (1 - lambda_k) * Phi(mu_k / sigma_k)
                                 +    lambda_k  * Phi((mu_k + mu_J)
                                                       / sqrt(sigma_k^2 + sigma_J^2)) ]

  lambda is INSIDE the sum and indexed by the destination regime k, so the
  danger level is dynamic: it tracks the hidden regime.
"""

from __future__ import annotations

from typing import List

import numpy as np
from scipy.stats import norm

from .config import Config


def p_true_for_regime(regime_index: int, cfg: Config) -> float:
    """Closed-form P(next log-return >= 0 | current regime == regime_index)."""
    T_row = cfg.transition_matrix[regime_index]
    total = 0.0
    for k, reg in enumerate(cfg.regimes):
        mu_k, sig_k, lam_k = reg.mu, reg.sigma, reg.lambda_
        no_jump = (1.0 - lam_k) * norm.cdf(mu_k / sig_k)
        with_jump = lam_k * norm.cdf(
            (mu_k + cfg.jump_mu) / np.sqrt(sig_k ** 2 + cfg.jump_sigma ** 2)
        )
        total += T_row[k] * (no_jump + with_jump)
    return float(total)


def p_true_all_regimes(cfg: Config) -> List[float]:
    """``p_true`` for every regime index, in regime order."""
    return [p_true_for_regime(i, cfg) for i in range(cfg.n_regimes)]


# --- world v2: semi-Markov aging (closed form in (regime, age)) ----------------
#
# With an aging exit hazard h_i(a) (config.hazard) the next step either stays
# (prob 1 - h_i(a), return drawn under regime i) or exits to k != i per the
# renormalized off-diagonal row (config.exit_row), return drawn under k. The
# one-bar up-probability of a fixed regime is the same Merton mixture as in v1
# (up_prob_for_regime below — the inner bracket of p_true_for_regime), so:
#
#   p_true(i, a) = (1 - h_i(a)) * u_i  +  h_i(a) * sum_{k != i} exit_row[k] * u_k
#
# For a constant hazard h = 1 - T[i,i] this reduces ALGEBRAICALLY to the v1
# formula, which is what the consistency check in the gate asserts.

def up_prob_for_regime(k: int, cfg: Config) -> float:
    """P(one bar's log-return >= 0 | the bar is produced by regime ``k``)."""
    reg = cfg.regimes[k]
    no_jump = (1.0 - reg.lambda_) * norm.cdf(reg.mu / reg.sigma)
    with_jump = reg.lambda_ * norm.cdf(
        (reg.mu + cfg.jump_mu) / np.sqrt(reg.sigma ** 2 + cfg.jump_sigma ** 2)
    )
    return float(no_jump + with_jump)


def p_true_for_state(regime_index: int, age: int, cfg: Config) -> float:
    """Closed-form P(next log-return >= 0 | regime i has lasted ``age`` steps)."""
    h = cfg.hazard(regime_index, age)
    exit_row = cfg.exit_row(regime_index)
    stay = (1.0 - h) * up_prob_for_regime(regime_index, cfg)
    leave = h * sum(
        exit_row[k] * up_prob_for_regime(k, cfg)
        for k in range(cfg.n_regimes) if k != regime_index
    )
    return float(stay + leave)
