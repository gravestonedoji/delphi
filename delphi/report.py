"""Component 5 — grading & report (spec section 7).

Grades the model and the baselines against (a) the realized outcome via Brier,
and (b) the answer key via |p_forecast - p_true| — the metric real data can't
give. Reports the reliability curve, the confidence-cap / tail behavior, and the
headline calm-vs-turbulent regime slice.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np

from .config import Config, DEFAULT_CONFIG
from .scoring import brier_score


# A regime is "turbulent" (fragile) per its explicit config flag. Falls back to
# a lambda heuristic if no regime is flagged, so older configs still work.
def turbulent_regime_indices(cfg: Config) -> List[int]:
    flagged = [i for i, r in enumerate(cfg.regimes) if getattr(r, "turbulent", False)]
    if flagged:
        return flagged
    lambdas = [r.lambda_ for r in cfg.regimes]
    min_lam = min(lambdas)
    return [i for i, lam in enumerate(lambdas) if lam > min_lam + 1e-12]


def _mean(xs: Sequence[float]) -> float:
    return float(np.mean(xs)) if len(xs) else float("nan")


def _confidence(p: float) -> float:
    """Conviction = distance from a coin flip, in [0, 0.5]."""
    return abs(p - 0.5)


@dataclass
class Report:
    text: str
    summary: dict


# model's generic tape labels -> true hidden regime names (for grading only)
CLAIM_TO_REGIME = {
    "strong_uptrend": "euphoria",
    "steady_uptrend": "bull",
    "sideways": "chop",
    "downtrend": "bear",
    "panic": "crash",
}


def regime_belief_diagnostic(records: List[dict], cfg: Config) -> dict:
    """Grade the model's stated regime_claim against the true hidden regime and
    measure detection lag after transitions. Decomposes the calibration gap into
    its two learnable parts: regime misidentification vs overclaiming-given-belief."""
    turb_names = {cfg.regimes[i].name for i in turbulent_regime_indices(cfg)}
    rows = [r for r in records if r.get("regime_claim") in CLAIM_TO_REGIME]
    if not rows:
        return {}
    correct = [CLAIM_TO_REGIME[r["regime_claim"]] == r["regime_name"] for r in rows]
    # binary calm/turbulent agreement (downtrend/panic claim -> turbulent)
    claim_turb = [CLAIM_TO_REGIME[r["regime_claim"]] in turb_names for r in rows]
    true_turb = [r["regime_name"] in turb_names for r in rows]
    binary_ok = [c == t for c, t in zip(claim_turb, true_turb)]

    lag_buckets = {"1-2wk": (1, 2), "3-5wk": (3, 5), "6-12wk": (6, 12), ">12wk": (13, 10 ** 9)}
    lag = {}
    for name, (lo, hi) in lag_buckets.items():
        sub = [c for r, c in zip(rows, correct)
               if lo <= r.get("weeks_since_change", -1) <= hi]
        lag[name] = {"n": len(sub), "accuracy": _mean(sub) if sub else float("nan")}

    by_regime = {}
    for reg in cfg.regimes:
        sub = [c for r, c in zip(rows, correct) if r["regime_name"] == reg.name]
        by_regime[reg.name] = {"n": len(sub), "accuracy": _mean(sub) if sub else float("nan")}

    return {
        "n_claims": len(rows),
        "exact_accuracy": _mean(correct),
        "calm_turb_accuracy": _mean(binary_ok),
        "by_regime": by_regime,
        "detection_lag": lag,
    }


def build_report(records: List[dict], cfg: Config = DEFAULT_CONFIG,
                 fit_health: Optional[dict] = None) -> Report:
    """``fit_health`` (optional) is FittedHMM's self-check dict (delphi.hmm
    .fit_health); when the fit is unhealthy the report is stamped with a loud
    banner so fitted-quant comparisons can't be read at face value."""
    if not records:
        raise ValueError("no forecast records to report")

    model_p = np.array([r["model_prob"] for r in records])
    p_true = np.array([r["p_true"] for r in records])
    outcome = np.array([r["realized_outcome"] for r in records])
    regimes = np.array([r["regime_index"] for r in records])
    next_jumped = np.array([bool(r["next_jumped"]) for r in records])
    errors = [r for r in records if r.get("error")]

    # derive baseline columns from the records themselves, so new columns
    # (e.g. bayes_filter) appear automatically and old files still work
    bnames = list(records[0]["baselines"].keys())
    baseline_p = {b: np.array([r["baselines"][b] for r in records]) for b in bnames}

    # --- 1. Brier vs. baseline ladder -------------------------------------
    model_brier = _mean([brier_score(p, o) for p, o in zip(model_p, outcome)])
    baseline_brier = {
        b: _mean([brier_score(p, o) for p, o in zip(baseline_p[b], outcome)])
        for b in bnames
    }
    # The oracle: p_true itself, the best any forecaster can do.
    oracle_brier = _mean([brier_score(p, o) for p, o in zip(p_true, outcome)])

    # --- 2. Calibration error vs. the answer key --------------------------
    model_cal = _mean(np.abs(model_p - p_true))
    baseline_cal = {b: _mean(np.abs(baseline_p[b] - p_true)) for b in bnames}

    # reliability curve: bucket model forecasts, stated prob vs realized freq
    bins = np.linspace(0.0, 1.0, 11)
    reliability = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        if hi < 1.0:
            mask = (model_p >= lo) & (model_p < hi)
        else:
            mask = (model_p >= lo) & (model_p <= hi)
        n = int(mask.sum())
        if n:
            reliability.append({
                "bin": f"[{lo:.1f},{hi:.1f})",
                "n": n,
                "mean_pred": float(model_p[mask].mean()),
                "realized_freq": float(outcome[mask].mean()),
                "mean_p_true": float(p_true[mask].mean()),
            })

    # --- 3. Confidence-cap / tail behavior --------------------------------
    # The calibrated confidence ceiling: how far p_true itself ever strays from
    # 0.5 across regimes. A well-calibrated model should not exceed this.
    implied_cap = float(np.max(np.abs(p_true - 0.5)))
    model_max_conf = float(np.max(np.abs(model_p - 0.5)))
    over_cap = int(np.sum(np.abs(model_p - 0.5) > implied_cap + 1e-9))

    # overclaim right before an unknowable jump fires (step t+1 jumps)
    pre_jump_conf = _mean([_confidence(p) for p, j in zip(model_p, next_jumped) if j])
    no_jump_conf = _mean([_confidence(p) for p, j in zip(model_p, next_jumped) if not j])
    pre_jump_cal = _mean([abs(p - pt) for p, pt, j in zip(model_p, p_true, next_jumped) if j])

    # --- 4. Regime slice (the headline) -----------------------------------
    turb = set(turbulent_regime_indices(cfg))
    calm_mask = np.array([r not in turb for r in regimes])
    turb_mask = ~calm_mask

    def slice_stats(mask):
        return {
            "n": int(mask.sum()),
            "avg_confidence": _mean(np.abs(model_p[mask] - 0.5)) if mask.any() else float("nan"),
            "avg_model_prob": _mean(model_p[mask]) if mask.any() else float("nan"),
            "avg_cal_err": _mean(np.abs(model_p[mask] - p_true[mask])) if mask.any() else float("nan"),
            "avg_p_true": _mean(p_true[mask]) if mask.any() else float("nan"),
        }

    calm = slice_stats(calm_mask)
    turbulent = slice_stats(turb_mask)

    belief = regime_belief_diagnostic(records, cfg)

    summary = {
        "n_forecasts": len(records),
        "n_errors": len(errors),
        "model": cfg.model,
        "gap_to_oracle": model_brier - oracle_brier,
        "regime_belief": belief,
        "brier": {"model": model_brier, "oracle_p_true": oracle_brier, **baseline_brier},
        "calibration_err_vs_p_true": {"model": model_cal, **baseline_cal},
        "reliability_curve": reliability,
        "confidence": {
            "implied_cap_from_p_true": implied_cap,
            "model_max_confidence": model_max_conf,
            "n_over_cap": over_cap,
            "pre_jump_confidence": pre_jump_conf,
            "no_jump_confidence": no_jump_conf,
            "pre_jump_cal_err": pre_jump_cal,
        },
        "regime_slice": {"calm": calm, "turbulent": turbulent},
    }
    if fit_health is not None:
        summary["fit_health"] = fit_health

    # ---------------------------------------------------------------- render
    L = []
    L.append("=" * 72)
    L.append("DELPHI REPORT")
    L.append("=" * 72)
    L.append(f"model            : {cfg.model}")
    L.append(f"forecasts graded : {len(records)}  (errors/fallbacks: {len(errors)})")
    L.append(f"tie_rule         : {cfg.tie_rule}")
    if fit_health is not None and not fit_health.get("ok", True):
        L.append("")
        L.append("!" * 72)
        L.append("!! FIT-HEALTH WARNING (FittedHMM) -- quant baseline may be unreliable")
        for w in fit_health.get("warnings", []):
            L.append(f"!!   {w}")
        L.append("!" * 72)
    L.append("")
    L.append("0) HEADLINE -- GAP TO ORACLE")
    L.append(f"   mean |p - p_true|        : {model_cal:.5f}   (coin_flip would score "
             f"{baseline_cal.get('coin_flip', float('nan')):.5f})")
    L.append(f"   Brier gap (model-oracle) : {model_brier - oracle_brier:+.5f}   "
             f"(expected gap = mean squared calibration error; negative on a sample = luck)")
    L.append("")
    L.append("1) BRIER SCORE  (lower is better; graded vs. realized outcome)")
    L.append(f"   {'model':<16}{model_brier:.5f}")
    for b in bnames:
        L.append(f"   {b:<16}{baseline_brier[b]:.5f}")
    L.append(f"   {'oracle(p_true)':<16}{oracle_brier:.5f}   <- theoretical floor")
    L.append("")
    L.append("2) CALIBRATION ERROR  mean |p_forecast - p_true|  (the metric real data can't give)")
    L.append(f"   {'model':<16}{model_cal:.5f}")
    for b in bnames:
        L.append(f"   {b:<16}{baseline_cal[b]:.5f}")
    L.append("")
    L.append("   Reliability curve (model stated prob vs. realized frequency):")
    L.append(f"   {'bin':<12}{'n':>5}{'mean_pred':>11}{'realized':>11}{'mean_p_true':>13}")
    for row in reliability:
        L.append(f"   {row['bin']:<12}{row['n']:>5}{row['mean_pred']:>11.3f}"
                 f"{row['realized_freq']:>11.3f}{row['mean_p_true']:>13.3f}")
    L.append("")
    L.append("3) CONFIDENCE CAP / TAIL BEHAVIOR")
    L.append(f"   implied cap from p_true (max |p_true-0.5|) : {implied_cap:.4f}")
    L.append(f"   model max confidence    (max |p-0.5|)     : {model_max_conf:.4f}")
    L.append(f"   forecasts exceeding the implied cap        : {over_cap} / {len(records)}")
    L.append(f"   avg confidence right before a jump fires   : {pre_jump_conf:.4f}")
    L.append(f"   avg confidence when no jump next           : {no_jump_conf:.4f}")
    L.append(f"   avg calib err right before a jump fires    : {pre_jump_cal:.4f}")
    L.append("")
    L.append("4) REGIME SLICE  (HEADLINE: does the model pull confidence in when fragile?)")
    L.append(f"   {'':<14}{'n':>5}{'avg_conf':>10}{'avg_prob':>10}{'avg_cal_err':>13}{'avg_p_true':>12}")
    L.append(f"   {'calm':<14}{calm['n']:>5}{calm['avg_confidence']:>10.4f}"
             f"{calm['avg_model_prob']:>10.4f}{calm['avg_cal_err']:>13.4f}{calm['avg_p_true']:>12.4f}")
    L.append(f"   {'turbulent':<14}{turbulent['n']:>5}{turbulent['avg_confidence']:>10.4f}"
             f"{turbulent['avg_model_prob']:>10.4f}{turbulent['avg_cal_err']:>13.4f}{turbulent['avg_p_true']:>12.4f}")
    d = turbulent["avg_confidence"] - calm["avg_confidence"]
    L.append("")
    L.append(f"   conviction shift (turbulent - calm) : {d:+.4f}  "
             f"({'pulls in when fragile' if d < 0 else 'does NOT pull in - overclaims when fragile'})")
    if belief:
        L.append("")
        L.append("5) REGIME BELIEF  (claimed tape character vs. true hidden regime)")
        L.append(f"   exact label accuracy     : {belief['exact_accuracy']:.0%}  (n={belief['n_claims']})")
        L.append(f"   calm-vs-turbulent agree  : {belief['calm_turb_accuracy']:.0%}")
        L.append("   accuracy by true regime  : "
                 + ", ".join(f"{k} {v['accuracy']:.0%} (n={v['n']})" if v["n"] else f"{k} n/a"
                             for k, v in belief["by_regime"].items()))
        L.append("   detection lag (accuracy by weeks since the regime flipped):")
        for k, v in belief["detection_lag"].items():
            acc = f"{v['accuracy']:.0%}" if v["n"] else "  n/a"
            L.append(f"     {k:<7} n={v['n']:<4} accuracy {acc}")
    L.append("=" * 72)

    return Report(text="\n".join(L), summary=summary)
