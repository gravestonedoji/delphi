"""Pure scoring primitives (spec section 10).

Ported — not imported — from Pythia's ``scoring.py`` so Delphi drags in no
yfinance/SQLite. These three functions are self-contained and have no LLM or
network dependency.

The up/down convention is centralized in ``compute_outcome`` via ``tie_rule``
so the generator, answer key, baselines, and prompt stay comparable.
"""

from __future__ import annotations


def brier_score(probability: float, outcome: float) -> float:
    """Single-trial Brier score: (p_f - o)^2, with o in {0.0, 1.0}."""
    return (float(probability) - float(outcome)) ** 2


def compute_outcome(anchor_close: float, resolved_close: float, tie_rule: str = ">=") -> float:
    """Realized binary outcome of an 'up' claim: 1.0 if up (per tie_rule) else 0.0.

    tie_rule ">=" treats a flat close as up; ">" treats it as down.
    """
    if tie_rule == ">=":
        return 1.0 if resolved_close >= anchor_close else 0.0
    if tie_rule == ">":
        return 1.0 if resolved_close > anchor_close else 0.0
    raise ValueError(f"unknown tie_rule {tie_rule!r}")


def is_hit(probability: float, outcome: float, threshold: float = 0.5) -> bool:
    """Did the directional call land? A forecast above ``threshold`` claims 'up'
    (outcome 1.0); at/below claims 'down' (outcome 0.0). A hit is agreement.
    """
    claimed_up = probability > threshold
    realized_up = outcome >= 1.0
    return claimed_up == realized_up
