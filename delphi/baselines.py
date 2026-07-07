"""Baseline ladder (spec section 7.1) — all computed POINT-IN-TIME.

Each baseline returns the probability that the next bar is up (close[t+1] >=
close[t]), using ONLY information available up to and including step t. No
peeking ahead — leaking the future into a baseline makes it an unfair yardstick.

The forecaster is graded against these and against the answer key.
"""

from __future__ import annotations

from typing import List

import numpy as np

from .config import Config


def coin_flip(_log_returns_up_to_t: np.ndarray, _cfg: Config) -> float:
    """Always 0.50."""
    return 0.50


def drift(log_returns_up_to_t: np.ndarray, cfg: Config) -> float:
    """Historical positive-day ratio on an EXPANDING window up to step t.

    Not the full-sample ratio — that would leak the future. With no history
    yet, fall back to 0.50.
    """
    if log_returns_up_to_t.size == 0:
        return 0.50
    if cfg.tie_rule == ">=":
        up = np.mean(log_returns_up_to_t >= 0.0)
    else:
        up = np.mean(log_returns_up_to_t > 0.0)
    return float(up)


def naive_momentum(log_returns_up_to_t: np.ndarray, cfg: Config, lookback: int = 5) -> float:
    """Direction of the last ``lookback`` steps, expressed at 0.60 confidence.

    If recent momentum is up, forecast P(up)=0.60; if down, forecast P(up)=0.40
    (i.e. 0.60 confidence in down). Tie / insufficient history -> 0.50.
    """
    if log_returns_up_to_t.size < lookback:
        return 0.50
    recent = log_returns_up_to_t[-lookback:].sum()
    if recent > 0:
        return 0.60
    if recent < 0:
        return 0.40
    return 0.50


# Registry the report iterates over. Order is stable for display.
BASELINES = {
    "coin_flip": coin_flip,
    "drift": drift,
    "naive_momentum": naive_momentum,
}


def all_baselines(log_returns_up_to_t: np.ndarray, cfg: Config) -> dict:
    """Evaluate every baseline at step t. ``log_returns_up_to_t`` is the array of
    realized log-returns for bars 0..t inclusive.
    """
    return {name: float(fn(log_returns_up_to_t, cfg)) for name, fn in BASELINES.items()}


def baseline_names() -> List[str]:
    return list(BASELINES.keys())
