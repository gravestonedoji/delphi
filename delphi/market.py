"""Synthetic prediction-market consensus (the Delphi-first half of the odds plan).

Builds a plausible "crowd price" for every step of a generated path WITHOUT any
real market data, so we can test whether an odds-informed LLM *improves on* a
consensus or just *anchors to* it — while knowing exactly when the consensus was
wrong (we have p_true). Per the project's hard order rule, this must run before
real odds ever touch a forecaster prompt.

The consensus is a FittedHMM forward filter (the "smart crowd": a competent quant
fit out-of-sample), degraded three realistic ways:
  - LAG: the crowd digests news slowly — its price reflects the tape `lag` bars ago.
  - FAVORITE-LONGSHOT BIAS: extremes are shrunk toward 0.5 (longshots overpriced),
    the canonical prediction-market distortion.
  - NOISE: idiosyncratic order-flow jitter, seeded and reproducible.

So the consensus is genuinely informative (it tracks the readable signal) but
imperfect in KNOWN ways — which is what lets the grader separate edge from echo.
"""

from __future__ import annotations

import numpy as np

from .config import Config, DEFAULT_CONFIG
from .generator import Path
from .hmm import FittedHMM


def consensus_stream(
    path: Path,
    cfg: Config = DEFAULT_CONFIG,
    *,
    lag: int = 2,
    shrink: float = 0.85,
    noise_sd: float = 0.03,
    seed_offset: int = 777,
) -> np.ndarray:
    """Return consensus[t] = the crowd's price for P(close[t+1] >= close[t]).

    Indexed exactly like OracleFilter.filter_path's output (anchor step t), so it
    can be injected per-step and stored next to the bayes_filter baseline.
    Deterministic given (path seed, params) — safe to recompute at grading time.
    """
    returns = path.log_returns()
    crowd = FittedHMM.train(cfg)            # out-of-sample by construction
    p = crowd.filter_path(returns)
    lagged = np.empty_like(p)
    if lag > 0:
        lagged[:lag] = 0.5                   # no information yet -> fair coin
        lagged[lag:] = p[:-lag]
    else:
        lagged[:] = p
    rng = np.random.default_rng(cfg.seed + seed_offset)
    biased = 0.5 + shrink * (lagged - 0.5) + rng.normal(0.0, noise_sd, len(lagged))
    return np.clip(biased, 0.02, 0.98)


def render_consensus(t: int, price: float) -> str:
    """The one prompt block the informed arm sees. Deliberately neutral: it states
    the price without coaching the model to trust or distrust it."""
    return (
        f"External market: a liquid prediction market currently prices "
        f"P(Close[{t + 1}] >= Close[{t}]) at {price:.2f}."
    )
