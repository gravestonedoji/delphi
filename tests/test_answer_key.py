"""The answer-key self-test — THE GATE (spec sections 4 and 12).

For each regime: fix the current state, simulate ~1,000,000 next-steps with the
real generator process, and confirm the empirical fraction of up-moves matches
the closed-form ``p_true`` within tolerance. If empirical and formula diverge,
the answer key is wrong and every downstream calibration number is silently
meaningless. Nothing that calls an LLM may be built until this passes.

The AGING world (world v2, config.AGING_CONFIG) gets the same treatment over
the expanded (regime, age) state — ages sampled across the hazard ramp and past
saturation — plus two closed-form consistency checks: the constant-hazard
formula must reduce algebraically to the v1 formula, and each aging regime's
mean dwell (the hazards were calibrated for this) must match its v1 value.

Runnable as a plain script (``python -m tests.test_answer_key``) or via pytest.
"""

from __future__ import annotations

import math

import numpy as np

from delphi.answer_key import p_true_for_regime, p_true_for_state
from delphi.config import AGING_CONFIG, DEFAULT_CONFIG, Config
from delphi.generator import simulate_next_returns

N_SIM = 1_000_000


def _empirical(returns: np.ndarray, cfg: Config) -> float:
    if cfg.tie_rule == ">=":
        return float(np.mean(returns >= 0.0))
    return float(np.mean(returns > 0.0))


def _tolerance(closed: float) -> float:
    # standard error of a proportion; tolerance = generous 6 sigma, floored.
    se = math.sqrt(max(closed * (1.0 - closed), 1e-9) / N_SIM)
    return max(6.0 * se, 0.002)


def _check_regime(i: int, cfg: Config, rng: np.random.Generator, age: int | None = None):
    if cfg.semi_markov:
        closed = p_true_for_state(i, age, cfg)
        returns = simulate_next_returns(i, N_SIM, cfg, rng, age=age)
    else:
        closed = p_true_for_regime(i, cfg)
        returns = simulate_next_returns(i, N_SIM, cfg, rng)
    empirical = _empirical(returns, cfg)
    diff = abs(empirical - closed)
    return closed, empirical, diff, _tolerance(closed)


def _mean_dwell(i: int, cfg: Config, max_d: int = 100_000) -> float:
    """Closed-form mean dwell of regime i under its (possibly aging) hazard."""
    surv, total = 1.0, 0.0
    for d in range(1, max_d + 1):
        total += surv  # P(D >= d)
        surv *= 1.0 - cfg.hazard(i, d)
        if surv < 1e-15:
            break
    return total


def run(cfg: Config = DEFAULT_CONFIG) -> bool:
    if cfg.semi_markov:
        return run_aging(cfg)  # an aging world must be gated over (regime, age)
    rng = np.random.default_rng(20260608)
    all_ok = True
    print(f"Answer-key self-test  (N={N_SIM:,} per regime, tie_rule={cfg.tie_rule!r})")
    print("-" * 72)
    print(f"{'regime':<12}{'closed-form':>14}{'empirical':>14}{'|diff|':>12}{'tol':>10}  ok")
    print("-" * 72)
    for i, reg in enumerate(cfg.regimes):
        closed, empirical, diff, tol = _check_regime(i, cfg, rng)
        ok = diff <= tol
        all_ok = all_ok and ok
        print(f"{reg.name:<12}{closed:>14.6f}{empirical:>14.6f}{diff:>12.6f}"
              f"{tol:>10.6f}  {'PASS' if ok else 'FAIL'}")
    print("-" * 72)
    print("RESULT:", "ALL PASS" if all_ok else "FAILURE")
    return all_ok


def run_aging(cfg: Config = AGING_CONFIG) -> bool:
    """The world-v2 gate: empirical vs closed form over (regime, age)."""
    assert cfg.semi_markov, "run_aging needs an aging config"
    rng = np.random.default_rng(20260610)
    all_ok = True
    print(f"\nAging-world self-test  (N={N_SIM:,} per (regime, age) state)")
    print("-" * 76)
    print(f"{'regime':<12}{'age':>5}{'closed-form':>14}{'empirical':>14}"
          f"{'|diff|':>12}{'tol':>10}  ok")
    print("-" * 76)
    for i, reg in enumerate(cfg.regimes):
        m = max(reg.hazard_ramp, 1)
        ages = sorted({1, max(1, m // 2), m, m + 10})  # ramp + past saturation
        for age in ages:
            closed, empirical, diff, tol = _check_regime(i, cfg, rng, age=age)
            ok = diff <= tol
            all_ok = all_ok and ok
            print(f"{reg.name:<12}{age:>5}{closed:>14.6f}{empirical:>14.6f}"
                  f"{diff:>12.6f}{tol:>10.6f}  {'PASS' if ok else 'FAIL'}")

    # consistency: constant hazard must reduce to the v1 closed form
    for i in range(DEFAULT_CONFIG.n_regimes):
        v1 = p_true_for_regime(i, DEFAULT_CONFIG)
        v2 = p_true_for_state(i, 1, DEFAULT_CONFIG)  # geometric: age-independent
        if abs(v1 - v2) > 1e-12:
            print(f"CONSISTENCY FAIL regime {i}: v1 {v1!r} != constant-hazard {v2!r}")
            all_ok = False

    # calibration: aging mean dwells must match the v1 geometric mean dwells
    print("-" * 76)
    for i, reg in enumerate(cfg.regimes):
        target = 1.0 / (1.0 - cfg.transition_matrix[i][i])
        got = _mean_dwell(i, cfg)
        ok = abs(got - target) / target <= 0.02
        all_ok = all_ok and ok
        print(f"{reg.name:<12} mean dwell {got:7.2f} vs v1 {target:7.2f}  "
              f"{'PASS' if ok else 'FAIL'}")
    print("-" * 76)
    print("AGING RESULT:", "ALL PASS" if all_ok else "FAILURE")
    return all_ok


def test_answer_key_matches_simulation():
    """pytest entry point."""
    assert run(DEFAULT_CONFIG)


def test_aging_answer_key_matches_simulation():
    """pytest entry point for the world-v2 gate."""
    assert run_aging(AGING_CONFIG)


if __name__ == "__main__":
    import sys
    ok = run() and run_aging()
    sys.exit(0 if ok else 1)
