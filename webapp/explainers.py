"""Plain-English explainer texts + number-driven verdict sentences.

Every metric the results screens show gets: what it measures, what good/bad
looks like, and a one-line verdict GENERATED from the actual numbers. All
semantics come from delphi/report.py and selfserve.py — nothing here computes,
it only narrates numbers computed elsewhere.

DRAFT STATUS: these texts ship to the user for approval before being final.
"""

from __future__ import annotations

import numpy as np

# ------------------------------------------------------------------ statics

LESSON_PANEL = {
    "title": "Why grade against p_true instead of what actually happened?",
    "body": (
        "In a real market the price moves once — a single coin flip — so a forecast "
        "can only be graded against that one noisy outcome (the Brier score). Delphi "
        "generates its own price world from a known random process, so it also knows "
        "the TRUE probability of the next move (p_true) at every step, and can grade "
        "|forecast − p_true| directly.\n\n"
        "This distinction is the project's central finding: graded only against real "
        "outcomes, an overconfident model looks about as good as a coin flip. Graded "
        "against the answer key, the same model can be ~3× further from the truth than "
        "the coin. Outcome-based scoring HIDES miscalibration; the answer key exposes "
        "it. Every table below shows both gradings so you can see the gap yourself."
    ),
}

METRICS = {
    "cal_err": {
        "name": "Calibration error (vs p_true)",
        "what": ("The average distance between the stated probability and the TRUE "
                 "probability of the next bar closing up: mean |p_forecast − p_true|. "
                 "This is the metric real markets can never give you — only this "
                 "synthetic world, where p_true is known in closed form, can."),
        "good_bad": ("Lower is better. The Bayes ceiling row is the best any reader of "
                     "this tape can mathematically do (its remaining error is "
                     "irreducible regime-uncertainty). The coin row is what you get by "
                     "always saying 50%. An arm above the coin is reading the tape "
                     "WORSE than ignoring it."),
    },
    "overconf": {
        "name": "Overconfidence rate",
        "what": ("The share of forecasts that claimed MORE conviction than the truth "
                 "allowed: |p_forecast − 0.5| greater than |p_true − 0.5|. Each such "
                 "forecast bet harder than the world's actual odds justified."),
        "good_bad": ("Lower is better; ~50% would be unbiased noise around the right "
                     "conviction. Persistent values well above 50% are the signature "
                     "failure of LLM forecasters in this harness — invisible in "
                     "outcome-based scores, lethal when compounding bets."),
    },
    "capture": {
        "name": "Signal capture (vs the Bayes ceiling)",
        "what": ("How much of the READABLE signal in the tape the arm actually "
                 "extracted: (coin error − arm error) / (coin error − Bayes-ceiling "
                 "error). 0% = no better than a coin; 100% = the mathematical ceiling "
                 "(a Bayes filter that knows the world's true parameters)."),
        "good_bad": ("Higher is better. Negative means the arm is actively worse than "
                     "ignorance. Reference points from past experiments: raw DeepSeek "
                     "Flash ≈ 0%, a free fitted statistical model (HMM) ≈ 56%, the "
                     "best corrected LLM stacks ≈ 50%."),
    },
    "brier": {
        "name": "Brier score (vs what actually happened)",
        "what": ("The classic outcome-based score: (p_forecast − outcome)², averaged. "
                 "Outcome is 1 if the next bar closed up-or-flat, else 0. This is the "
                 "only score a real market can give you."),
        "good_bad": ("Lower is better, but differences are tiny and noisy: a coin "
                     "scores 0.25, and even the perfect forecaster (p_true itself) "
                     "only reaches ~0.24 here. That narrow spread is exactly why "
                     "outcome-based grading hides miscalibration — see the panel "
                     "above."),
    },
    "reliability": {
        "name": "Reliability curve",
        "what": ("Forecasts are bucketed by stated probability (x-axis). For each "
                 "bucket: how often the next bar ACTUALLY closed up (realized "
                 "frequency), and what the TRUE probability averaged (mean p_true). "
                 "The diagonal is perfect calibration — saying 70% should mean it "
                 "happens 70% of the time."),
        "good_bad": ("Points ON the diagonal = honest probabilities. Points below the "
                     "diagonal on the right side (and above it on the left) = "
                     "overconfidence: the model's 70% claims come true less often "
                     "than 70%. The p_true line shows how far honest conviction could "
                     "ever go in this world — roughly 0.30 to 0.72."),
    },
    "regime_slice": {
        "name": "Regime breakdown",
        "what": ("The hidden world runs five regimes (euphoria, bull, chop, bear, "
                 "crash — the forecaster never sees them). This slices each arm's error "
                 "by which regime the world was ACTUALLY in, plus the calm-vs-"
                 "turbulent headline: does the model pull its conviction in when the "
                 "world is fragile?"),
        "good_bad": ("A good forecaster's confidence drops in turbulent regimes "
                     "(negative conviction shift). Most LLMs do the opposite: they "
                     "keep claiming trend-confidence while the regime under them has "
                     "already flipped."),
    },
    "baselines": {
        "name": "The baseline ladder",
        "what": ("Every table pins five reference forecasters: coin (always 50%), "
                 "drift (the long-run upward drift measured point-in-time), momentum "
                 "(recent direction continues), FittedHMM (a statistical model fitted "
                 "from data alone — the 'realistic quant', costs $0), and the Bayes "
                 "ceiling (a filter using the world's TRUE parameters — the best "
                 "tape-reading can mathematically achieve)."),
        "good_bad": ("An LLM arm earns its keep only above FittedHMM — anything less "
                     "is available for free. Nothing can beat the Bayes ceiling "
                     "except by luck."),
    },
}

REGIME_NOTES = {
    "euphoria": "melt-up blow-off (~7wk, p_true 0.69) — can rug-pull straight to crash",
    "bull": "the long steady climb (~1.5yr, p_true 0.58) — ~79% of all history",
    "chop": "sideways drift (~17wk, p_true 0.50)",
    "bear": "2022-style slow grind down (~6mo, p_true 0.40)",
    "crash": "COVID-style panic (~3wk, p_true 0.36) — short, violent, V-recovers",
}


# ------------------------------------------------------------------ verdicts

def _pct(x: float) -> str:
    return f"{x:.0%}"


def verdict_calibration(m: dict) -> str:
    """m = selfserve.metrics dict (cal_err, coin_err, bayes_err)."""
    ce, coin, bayes = m["cal_err"], m["coin_err"], m["bayes_err"]
    if ce <= bayes * 1.10:
        return (f"Average miss vs the true odds: {ce:.4f} — essentially AT the Bayes "
                f"ceiling ({bayes:.4f}). This tape has nothing more to give.")
    if ce < coin:
        return (f"Average miss vs the true odds: {ce:.4f} — better than the coin "
                f"({coin:.4f}), still short of the ceiling ({bayes:.4f}).")
    return (f"Average miss vs the true odds: {ce:.4f} — WORSE than always saying 50% "
            f"({coin:.4f}). Reading the tape subtracted value here.")


def verdict_overconfidence(records: list[dict], conf_floor: float = 0.15) -> str:
    """The 'when it says 70%' sentence, computed from confident forecasts:
    stated conviction-side probability vs the true odds on the same side."""
    recs = [r for r in records if not r.get("error")]
    conf = [r for r in recs if abs(r["model_prob"] - 0.5) >= conf_floor]
    if len(conf) < 5:
        return ("This arm almost never strays far from 50:50, so there are too few "
                "confident calls to characterize its overconfidence.")
    stated = float(np.mean([max(r["model_prob"], 1 - r["model_prob"]) for r in conf]))
    truth = float(np.mean([r["p_true"] if r["model_prob"] >= 0.5 else 1 - r["p_true"]
                           for r in conf]))
    share = len(conf) / len(recs)
    if stated - truth > 0.02:
        return (f"When this arm takes a confident side (avg claim {_pct(stated)}, "
                f"{_pct(share)} of its forecasts), the true odds average only "
                f"{_pct(truth)} — it is overconfident by ~{stated - truth:.0%} per call.")
    if truth - stated > 0.02:
        return (f"When this arm takes a confident side (avg claim {_pct(stated)}), the "
                f"true odds average {_pct(truth)} — it is actually UNDER-confident.")
    return (f"When this arm takes a confident side (avg claim {_pct(stated)}), the true "
            f"odds average {_pct(truth)} — its conviction is roughly honest.")


def verdict_capture(m: dict) -> str:
    cap = m["capture"]
    if cap < 0:
        return (f"Signal capture {_pct(cap)}: worse than a coin flip — every bit of "
                "tape-reading made it less accurate, not more.")
    if cap < 0.25:
        return (f"Signal capture {_pct(cap)}: barely better than ignoring the tape; "
                "nearly all of the readable signal was left on the table.")
    if cap < 0.55:
        return (f"Signal capture {_pct(cap)}: a real edge over the coin, in the range "
                "of a free fitted statistical model (~56%).")
    return (f"Signal capture {_pct(cap)}: strong — approaching the mathematical "
            "ceiling for any reader of this tape.")


def verdict_brier_contrast(brier_model: float, brier_coin: float,
                           cal_model: float, cal_coin: float) -> str:
    """The §5 lesson, regenerated from this run's own numbers."""
    ratio = cal_model / max(cal_coin, 1e-9)
    if brier_coin and abs(brier_model - brier_coin) < 0.01:
        outcome_part = (f"Graded on what actually happened, this arm "
                        f"(Brier {brier_model:.3f}) is nearly indistinguishable from "
                        f"the coin ({brier_coin:.3f}).")
    elif brier_model < brier_coin:
        outcome_part = (f"Graded on what actually happened, this arm "
                        f"(Brier {brier_model:.3f}) edges out the coin ({brier_coin:.3f}).")
    else:
        outcome_part = (f"Graded on what actually happened, this arm "
                        f"(Brier {brier_model:.3f}) already trails the coin ({brier_coin:.3f}).")
    if ratio > 1.05:
        truth_part = (f" Graded against the TRUE odds, it sits {ratio:.1f}× further "
                      "from the truth than the coin — miscalibration the outcome "
                      "grading could not see.")
    elif ratio > 0.95:
        truth_part = (" Against the TRUE odds it is about level with the coin — the "
                      "tape-reading added nothing the answer key can detect.")
    else:
        truth_part = (f" Against the TRUE odds it beats the coin ({cal_model:.4f} vs "
                      f"{cal_coin:.4f}) — genuine signal, confirmed by the answer key.")
    return outcome_part + truth_part


def verdict_conviction_shift(calm_conf: float, turb_conf: float) -> str:
    d = turb_conf - calm_conf
    if d < -0.005:
        return (f"Conviction shift {d:+.4f}: it pulls confidence IN when the world "
                "turns fragile — the calibrated instinct.")
    if d > 0.005:
        return (f"Conviction shift {d:+.4f}: it claims MORE confidence in turbulent "
                "regimes — overclaiming exactly when the world is most dangerous.")
    return (f"Conviction shift {d:+.4f}: roughly the same confidence in calm and "
            "turbulent regimes — it does not seem to notice fragility either way.")


def run_paragraph(name: str, world: str, arms: dict[str, dict],
                  records_by_arm: dict[str, list[dict]]) -> str:
    """A read-aloud summary for someone who has never seen this project."""
    if not arms:
        return "No graded forecasts yet."
    ordered = sorted(arms.items(), key=lambda kv: kv[1]["cal_err"])
    best_label, best = ordered[0]
    coin, bayes = best["coin_err"], best["bayes_err"]
    n_total = sum(m["n"] for m in arms.values())
    world_s = ("the standard world" if world == "v1"
               else "the v2 aging world (regime lifetimes wear out; not comparable with v1 runs)")
    p = [(f"This run ('{name}') asked {len(arms)} forecaster arm"
          f"{'s' if len(arms) != 1 else ''} to read the same synthetic price tape in "
          f"{world_s} — {n_total} graded forecasts in total. Every arm saw identical "
          "worlds and identical steps, so differences are real, not luck.")]
    p.append(f"The best arm was '{best_label}': " + verdict_capture(best) +
             f" (Its average miss vs the true odds was {best['cal_err']:.4f}; always "
             f"guessing 50% would miss by {coin:.4f}, and a perfect reader of this "
             f"tape would still miss by {bayes:.4f} — that residual is genuine "
             "uncertainty no skill can remove.)")
    if len(ordered) > 1:
        worst_label, worst = ordered[-1]
        p.append(f"The weakest arm was '{worst_label}' at {worst['cal_err']:.4f} "
                 f"({_pct(worst['capture'])} of the readable signal).")
    ov = verdict_overconfidence(records_by_arm.get(best_label, []))
    ov = ov.replace("This arm", f"'{best_label}'").replace("this arm", f"'{best_label}'")
    p.append(ov)
    return " ".join(p)
