"""Computed tape features injected alongside the raw window (point-in-time).

LLMs are unreliable at doing arithmetic over 120 rows of OHLCV in their head, so
a raw-window-only prompt measures mental math as much as judgment. These
indicators are computed from EXACTLY the same public data the model already
sees (bars up to and including step t) -- no ground truth, no peeking ahead.
"""

from __future__ import annotations

from typing import List

import numpy as np


def compute_features(closes: np.ndarray, volumes: np.ndarray, t: int, window_start: int) -> dict:
    """Indicators over the visible window [window_start, t], anchored at t.

    ``closes``/``volumes`` are full-path arrays; only entries <= t are touched.
    """
    c = closes[window_start : t + 1]
    v = volumes[window_start : t + 1]
    r = np.diff(np.log(c)) if len(c) > 1 else np.array([0.0])

    def trailing_return(k: int) -> float:
        if len(c) <= k:
            return float("nan")
        return float(c[-1] / c[-1 - k] - 1.0)

    def trailing_vol(k: int) -> float:
        if len(r) < max(2, k):
            return float("nan")
        return float(np.std(r[-k:], ddof=1))

    # streak: consecutive weeks in the same direction ending at t (ties count up)
    streak = 0
    for x in r[::-1]:
        d = 1 if x >= 0 else -1
        if streak == 0:
            streak = d
        elif (streak > 0) == (d > 0):
            streak += d
        else:
            break

    high = float(np.max(c))
    return {
        "ret_4wk": trailing_return(4),
        "ret_12wk": trailing_return(12),
        "ret_26wk": trailing_return(26),
        "vol_4wk": trailing_vol(4),
        "vol_12wk": trailing_vol(12),
        "vol_26wk": trailing_vol(26),
        "drawdown_from_high": float(c[-1] / high - 1.0),
        "streak_weeks": int(streak),
        "vol_ratio_4_26": (trailing_vol(4) / trailing_vol(26))
        if np.isfinite(trailing_vol(26)) and trailing_vol(26) > 0 else float("nan"),
        "volume_ratio_4wk_vs_window": float(np.mean(v[-4:]) / np.mean(v)) if np.mean(v) > 0 else float("nan"),
    }


def render_features(feats: dict) -> str:
    def pct(x):
        return "n/a" if not np.isfinite(x) else f"{x * 100:+.1f}%"

    def num(x, fmt="{:.2f}"):
        return "n/a" if not np.isfinite(x) else fmt.format(x)

    lines: List[str] = ["Computed indicators (derived from the table above, weekly bars):"]
    lines.append(f"- trailing returns: 4wk {pct(feats['ret_4wk'])}, 12wk {pct(feats['ret_12wk'])}, "
                 f"26wk {pct(feats['ret_26wk'])}")
    lines.append(f"- realized weekly vol: 4wk {pct(feats['vol_4wk'])}, 12wk {pct(feats['vol_12wk'])}, "
                 f"26wk {pct(feats['vol_26wk'])} (vol ratio 4/26: {num(feats['vol_ratio_4_26'])})")
    lines.append(f"- drawdown from window high: {pct(feats['drawdown_from_high'])}")
    s = feats["streak_weeks"]
    lines.append(f"- current streak: {abs(s)} consecutive {'up' if s >= 0 else 'down'} week(s)")
    lines.append(f"- volume, last 4wk vs window avg: {num(feats['volume_ratio_4wk_vs_window'])}x")
    return "\n".join(lines)
