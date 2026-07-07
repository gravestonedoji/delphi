"""Component 1 — the generator (spec section 3).

A regime-switching jump-diffusion. Every form of chaos has a numeric dial in
the config; nothing is hand-injected. The world is insane to the forecaster but
fully specified to us.

Per-step order of operations (the answer key depends on this EXACTLY):
  1. The regime may transition per the hidden matrix T:  r_t ~ T[r_{t-1}, :]
  2. Draw a diffusion log-return ~ Normal(mu_k, sigma_k) for the NEW regime k.
  3. With probability lambda_k, add one jump ~ Normal(mu_J, sigma_J). At most
     one jump per step.
  4. Build an OHLC-style bar [Step, Open, High, Low, Close, Volume].

A bar's stored regime ``r_t`` is the regime that produced it; the ``p_true``
attached to step t is therefore P(close[t+1] >= close[t] | regime r_t), i.e. the
probability of the NEXT bar being up — which is exactly what the forecaster at
step t is asked to estimate.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np

from .answer_key import p_true_for_regime, p_true_for_state
from .config import Config, DEFAULT_CONFIG


@dataclass
class Bar:
    step: int
    open: float
    high: float
    low: float
    close: float
    volume: float
    # ground-truth fields (NEVER shown to the forecaster):
    regime_index: int     # r_t, the regime that produced this bar
    regime_name: str
    log_return: float     # the realized log-return into this bar
    jumped: bool          # did a jump fire on this step
    p_true_next: float    # P(close[t+1] >= close[t] | regime r_t [, age])
    regime_age: int = 1   # consecutive bars in r_t incl. this one (v2 ground truth)


@dataclass
class Path:
    bars: List[Bar]
    cfg: Config

    def closes(self) -> np.ndarray:
        return np.array([b.close for b in self.bars])

    def log_returns(self) -> np.ndarray:
        return np.array([b.log_return for b in self.bars])

    def regime_indices(self) -> np.ndarray:
        return np.array([b.regime_index for b in self.bars])


def _regime_arrays(cfg: Config):
    mu = np.array([r.mu for r in cfg.regimes])
    sigma = np.array([r.sigma for r in cfg.regimes])
    lam = np.array([r.lambda_ for r in cfg.regimes])
    return mu, sigma, lam


def simulate_next_returns(
    regime_index: int, n: int, cfg: Config, rng: np.random.Generator,
    age: int | None = None,
) -> np.ndarray:
    """Vectorized draw of ``n`` independent next-step log-returns, starting from
    a fixed current regime. This is the SAME process as one ``generate_path``
    step (transition -> diffusion -> maybe-jump) and is what the answer-key
    self-test simulates against the closed form.

    In the aging world (cfg.semi_markov) the current state is (regime, age),
    so ``age`` must be given: the transition draw becomes exit-with-h(age)
    toward the renormalized off-diagonal row.
    """
    mu, sigma, lam = _regime_arrays(cfg)
    if cfg.semi_markov:
        if age is None:
            raise ValueError("aging world: simulate_next_returns needs the regime age")
        h = cfg.hazard(regime_index, age)
        exit_row = np.asarray(cfg.exit_row(regime_index))
        leaves = rng.random(n) < h                             # step 1a: does it end?
        dest = np.where(
            leaves,
            rng.choice(cfg.n_regimes, size=n, p=exit_row),     # step 1b: where to
            regime_index,
        )
    else:
        T_row = np.asarray(cfg.transition_matrix[regime_index])
        dest = rng.choice(cfg.n_regimes, size=n, p=T_row)      # step 1: transition
    diffusion = rng.normal(mu[dest], sigma[dest])              # step 2: diffusion
    jump_fires = rng.random(n) < lam[dest]                     # step 3: maybe jump
    jumps = rng.normal(cfg.jump_mu, cfg.jump_sigma, size=n)
    return diffusion + np.where(jump_fires, jumps, 0.0)


def generate_path(cfg: Config = DEFAULT_CONFIG, *, start_price: float = 100.0) -> Path:
    """Generate one full path start-to-finish (length ``cfg.path_length``)."""
    rng = np.random.default_rng(cfg.seed)
    mu, sigma, lam = _regime_arrays(cfg)

    # Precompute the closed-form p_true. v1: one number per regime. v2 (aging):
    # one per (regime, age), and the hazard saturates at hazard_ramp so ages
    # beyond it share the last entry — the table is small and exact.
    p_true_by_regime = [p_true_for_regime(i, cfg) for i in range(cfg.n_regimes)]
    p_true_by_age = [
        [p_true_for_state(i, a, cfg)
         for a in range(1, max(r.hazard_ramp, 1) + 1)]
        for i, r in enumerate(cfg.regimes)
    ]

    def p_true_at(i: int, a: int) -> float:
        if not cfg.semi_markov:
            return p_true_by_regime[i]
        return p_true_by_age[i][min(a, max(cfg.regimes[i].hazard_ramp, 1)) - 1]

    exit_rows = [np.asarray(cfg.exit_row(i)) for i in range(cfg.n_regimes)]

    bars: List[Bar] = []
    # Start regime: draw from the stationary-ish prior = uniform; the sticky
    # matrix quickly takes over. Seeded, so reproducible.
    regime = int(rng.integers(cfg.n_regimes))
    age = 1
    prev_close = float(start_price)

    for t in range(cfg.path_length):
        # step 1: transition (regime may switch). The two worlds draw it
        # differently; the geometric branch is kept VERBATIM so v1 seeds
        # reproduce the exact paths of every graded experiment.
        if cfg.semi_markov:
            if rng.random() < cfg.hazard(regime, age):
                regime = int(rng.choice(cfg.n_regimes, p=exit_rows[regime]))
                age = 1
            else:
                age += 1
        else:
            new_regime = int(rng.choice(cfg.n_regimes, p=cfg.transition_matrix[regime]))
            age = age + 1 if new_regime == regime else 1
            regime = new_regime
        # step 2: diffusion
        ret = float(rng.normal(mu[regime], sigma[regime]))
        # step 3: at most one jump
        jumped = bool(rng.random() < lam[regime])
        if jumped:
            ret += float(rng.normal(cfg.jump_mu, cfg.jump_sigma))

        # step 4: build a plausible OHLC bar. Only Close drives the answer key;
        # O/H/L/Volume are cosmetic realism and carry no hidden regime label.
        open_ = prev_close
        close = open_ * float(np.exp(ret))
        # intrabar wick proportional to the realized magnitude + a touch of noise
        wick = abs(ret) + abs(rng.normal(0.0, sigma[regime]))
        hi = max(open_, close) * float(np.exp(0.5 * wick))
        lo = min(open_, close) * float(np.exp(-0.5 * wick))
        # volume rises with volatility and spikes on jumps (cosmetic)
        base_vol = 1_000_000.0
        volume = base_vol * (1.0 + 8.0 * abs(ret)) * (2.5 if jumped else 1.0)

        bars.append(
            Bar(
                step=t,
                open=round(open_, 4),
                high=round(hi, 4),
                low=round(lo, 4),
                close=round(close, 4),
                volume=round(volume, 1),
                regime_index=regime,
                regime_name=cfg.regimes[regime].name,
                log_return=ret,
                jumped=jumped,
                p_true_next=p_true_at(regime, age),
                regime_age=age,
            )
        )
        prev_close = close

    return Path(bars=bars, cfg=cfg)
