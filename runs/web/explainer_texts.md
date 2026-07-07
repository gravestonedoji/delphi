# Dashboard explainer texts (for approval)

Source of truth: `webapp/explainers.py`. The verdicts are templates filled from
each run's real numbers; examples below were generated from the actual showdown
checkpoints.

## 1. The opening lesson panel

**Why grade against p_true instead of what actually happened?**

In a real market the price moves once — a single coin flip — so a forecast can
only be graded against that one noisy outcome (the Brier score). Delphi
generates its own price world from a known random process, so it also knows the
TRUE probability of the next move (p_true) at every step, and can grade
|forecast − p_true| directly.

This distinction is the project's central finding: graded only against real
outcomes, an overconfident model looks about as good as a coin flip. Graded
against the answer key, the same model can be ~3× further from the truth than
the coin. Outcome-based scoring HIDES miscalibration; the answer key exposes
it. Every table below shows both gradings so you can see the gap yourself.

## 2. Metric panels

### Calibration error (vs p_true)
- What: The average distance between the stated probability and the TRUE
  probability of the next bar closing up: mean |p_forecast − p_true|. This is
  the metric real markets can never give you — only this synthetic world, where
  p_true is known in closed form, can.
- Good/bad: Lower is better. The Bayes ceiling row is the best any reader of
  this tape can mathematically do (its remaining error is irreducible
  regime-uncertainty). The coin row is what you get by always saying 50%. An
  arm above the coin is reading the tape WORSE than ignoring it.

### Overconfidence rate
- What: The share of forecasts that claimed MORE conviction than the truth
  allowed: |p_forecast − 0.5| greater than |p_true − 0.5|. Each such forecast
  bet harder than the world's actual odds justified.
- Good/bad: Lower is better; ~50% would be unbiased noise around the right
  conviction. Persistent values well above 50% are the signature failure of LLM
  forecasters in this harness — invisible in outcome-based scores, lethal when
  compounding bets.

### Signal capture (vs the Bayes ceiling)
- What: How much of the READABLE signal in the tape the arm actually extracted:
  (coin error − arm error) / (coin error − Bayes-ceiling error). 0% = no better
  than a coin; 100% = the mathematical ceiling (a Bayes filter that knows the
  world's true parameters).
- Good/bad: Higher is better. Negative means the arm is actively worse than
  ignorance. Reference points from past experiments: raw DeepSeek Flash ≈ 0%, a
  free fitted statistical model (HMM) ≈ 56%, the best corrected LLM stacks ≈ 50%.

### Brier score (vs what actually happened)
- What: The classic outcome-based score: (p_forecast − outcome)², averaged.
  Outcome is 1 if the next bar closed up-or-flat, else 0. This is the only
  score a real market can give you.
- Good/bad: Lower is better, but differences are tiny and noisy: a coin scores
  0.25, and even the perfect forecaster (p_true itself) only reaches ~0.24
  here. That narrow spread is exactly why outcome-based grading hides
  miscalibration — see the panel above.

### Reliability curve
- What: Forecasts are bucketed by stated probability (x-axis). For each bucket:
  how often the next bar ACTUALLY closed up (realized frequency), and what the
  TRUE probability averaged (mean p_true). The diagonal is perfect calibration
  — saying 70% should mean it happens 70% of the time.
- Good/bad: Points ON the diagonal = honest probabilities. Points below the
  diagonal on the right side (and above it on the left) = overconfidence: the
  model's 70% claims come true less often than 70%. The p_true line shows how
  far honest conviction could ever go in this world — roughly 0.30 to 0.72.

### Regime breakdown
- What: The hidden world runs five regimes (euphoria, bull, chop, bear, crash —
  the forecaster never sees them). This slices each arm's error by which regime
  the world was ACTUALLY in, plus the calm-vs-turbulent headline: does the
  model pull its conviction in when the world is fragile?
- Good/bad: A good forecaster's confidence drops in turbulent regimes (negative
  conviction shift). Most LLMs do the opposite: they keep claiming
  trend-confidence while the regime under them has already flipped.

### The baseline ladder
- What: Every table pins five reference forecasters: coin (always 50%), drift
  (the long-run upward drift measured point-in-time), momentum (recent
  direction continues), FittedHMM (a statistical model fitted from data alone —
  the 'realistic quant', costs $0), and the Bayes ceiling (a filter using the
  world's TRUE parameters — the best tape-reading can mathematically achieve).
- Good/bad: An LLM arm earns its keep only above FittedHMM — anything less is
  available for free. Nothing can beat the Bayes ceiling except by luck.

## 3. Generated verdicts (real examples from the showdown run)

- Overconfidence: "When this arm takes a confident side (avg claim 68%, 25% of
  its forecasts), the true odds average only 57% — it is overconfident by ~11%
  per call."  /  humble variant: "This arm almost never strays far from 50:50,
  so there are too few confident calls to characterize its overconfidence."
- Calibration: "Average miss vs the true odds: 0.0834 — WORSE than always
  saying 50% (0.0848). Reading the tape subtracted value here." / "better than
  the coin, still short of the ceiling" / "essentially AT the Bayes ceiling.
  This tape has nothing more to give."
- Capture tiers: "worse than a coin flip — every bit of tape-reading made it
  less accurate, not more" → "barely better than ignoring the tape" → "a real
  edge over the coin, in the range of a free fitted statistical model (~56%)"
  → "strong — approaching the mathematical ceiling."
- Brier contrast: "Graded on what actually happened, this arm (Brier 0.262)
  already trails the coin (0.250). Against the TRUE odds it is about level with
  the coin — the tape-reading added nothing the answer key can detect."
- Conviction shift: "Conviction shift +0.0098: it claims MORE confidence in
  turbulent regimes — overclaiming exactly when the world is most dangerous."
  / "it pulls confidence IN when the world turns fragile — the calibrated
  instinct."
- Per-run paragraph: "This run ('showdown') asked 4 forecaster arms to read the
  same synthetic price tape in the standard world — 1200 graded forecasts in
  total. Every arm saw identical worlds and identical steps, so differences are
  real, not luck. The best arm was 'anthropic/claude-haiku-4.5': Signal capture
  41%: a real edge over the coin, in the range of a free fitted statistical
  model (~56%). (...) The weakest arm was 'deepseek/deepseek-v4-flash' at
  0.0834 (3% of the readable signal)."
