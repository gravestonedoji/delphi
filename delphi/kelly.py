"""Kelly betting report -- calibration translated into money.

Each forecast becomes an even-money bet sized by the Kelly criterion:
  - believe P(up) = p > 0.5  ->  bet the fraction f = 2p - 1 of bankroll on up
  - believe p < 0.5          ->  bet f = 1 - 2p on down
  - p = 0.5                  ->  no bet
Win: bankroll *= (1 + f). Lose: bankroll *= (1 - f).

Kelly is the magnifying glass for overconfidence: stated probabilities ARE
position sizes, so an inflated edge means oversized bets, and the compounding
penalty for oversizing is brutal even when small-number calibration metrics
look mild. A perfectly calibrated bettor maximizes long-run growth; an
overconfident one can shrink to nothing while being "only 0.05 miscalibrated".
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class KellyResult:
    n_bets: int
    final_bankroll: float      # starting from 1.0
    log10_final: float
    mean_log_growth: float     # per bet, natural log
    max_drawdown: float        # worst peak-to-trough multiple - 1 (negative)
    avg_bet_fraction: float    # mean |f| over steps where a bet was placed


def bankroll_path(probs: np.ndarray, outcomes: np.ndarray) -> np.ndarray:
    """Bankroll after each bet, starting at 1.0. ``outcomes`` is 1.0 (up) / 0.0."""
    p = np.asarray(probs, float)
    o = np.asarray(outcomes, float)
    f = np.abs(2.0 * p - 1.0)                      # Kelly fraction at even money
    bet_up = p > 0.5
    won = np.where(bet_up, o >= 0.5, o < 0.5)
    mult = np.where(f == 0.0, 1.0, np.where(won, 1.0 + f, 1.0 - f))
    return np.cumprod(mult)


def evaluate(probs: np.ndarray, outcomes: np.ndarray) -> KellyResult:
    path = bankroll_path(probs, outcomes)
    f = np.abs(2.0 * np.asarray(probs, float) - 1.0)
    placed = f > 0
    peak = np.maximum.accumulate(np.concatenate([[1.0], path]))
    dd = float((path / peak[1:] - 1.0).min()) if len(path) else 0.0
    final = float(path[-1]) if len(path) else 1.0
    growth = float(np.log(final) / max(len(path), 1)) if final > 0 else float("-inf")
    return KellyResult(
        n_bets=int(placed.sum()),
        final_bankroll=final,
        log10_final=float(np.log10(final)) if final > 0 else float("-inf"),
        mean_log_growth=growth,
        max_drawdown=dd,
        avg_bet_fraction=float(f[placed].mean()) if placed.any() else 0.0,
    )
