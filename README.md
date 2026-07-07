# Delphi

A **synthetic calibration harness**. Delphi is a NEW project — not a fork of Pythia (its private
sibling: a live real-ETF forward-testing forecaster). It reuses only three pure scoring primitives
(`brier_score`, `compute_outcome`, `is_hit`) and nothing else. Full project state, experiments,
and findings live in [`summary.md`](summary.md).

## Why it exists

On real markets you never see the true probability of the next move — the price goes up or down
*once*, a single coin flip, so a forecast can only be graded against that one noisy outcome.

Delphi removes the noise. It **generates** its own price series from a known random process, so it
can compute the **true** probability that the next bar closes up — `p_true` — in closed form at
every step. It then grades a model's forecast against `p_true` directly, measuring
`|p_forecast − p_true|` cleanly, every step.

## The two components that are the whole point

1. **The generator** (`delphi/generator.py`) — a regime-switching jump-diffusion "dirty world".
   Hidden regimes with their own drift, volatility, and *jump rate* (so shocks cluster); a hidden
   transition matrix the forecaster never sees.
2. **The answer key** (`delphi/answer_key.py`) — the closed-form `p_true` at every step.

If you built only a forecaster that grades against the realized next close, you'd have a faster
copy of Pythia — the wrong project.

## Build status

- [x] Scaffold + config (`delphi/config.py`)
- [x] Generator (`delphi/generator.py`)
- [x] Answer key (`delphi/answer_key.py`)
- [x] **Answer-key self-test passing** (`tests/test_answer_key.py`) — the gate
- [x] Forecaster (`delphi/forecaster.py`)
- [x] Model wiring (OpenRouter, concurrent)
- [x] Baselines + grading/report (`delphi/baselines.py`, `delphi/report.py`)
- [x] HMM baselines (`delphi/hmm.py`): OracleFilter (the Bayes ceiling) + FittedHMM (the quant bar)
- [x] Isotonic calibration + Kelly betting report (`delphi/calibrate.py`, `delphi/kelly.py`)
- [x] Features, self-review, world viz (`delphi/features.py`, `delphi/reflect.py`, `delphi/viz.py`)
- [x] World v2: opt-in semi-Markov aging regimes (`AGING_CONFIG`), answer key still closed-form
- [x] CLI (`delphi/cli.py`): `selftest` / `generate` / `run` / `report` / `reflect` / `salvage` / `viz`
- [x] Self-serve resumable runners (`run_showdown.py` etc.) + terminal dashboard (`dashboard.py`)
- [x] Web dashboard (`webapp/`, `delphi_web.bat`)

## The web dashboard (no terminal needed)

Double-click **`delphi_web.bat`**. It opens http://127.0.0.1:8400 in your browser:

- **New run** — pick models (any OpenRouter id; the list is `showdown_models.txt`, shared with
  the CLI), pick preprompts, set seeds/steps, see the exact call count and estimated $ BEFORE
  launching. "Verify models" makes one cheap call per model to check the ids work.
- **Preprompts** — create and edit named system prompts; every run pairs each selected model
  with each selected preprompt on identical steps.
- **Monitor** — live progress; RUNNING / STALLED / DEAD / DONE. Runs are detached processes:
  closing the browser or this server loses NOTHING. A dead run resumes with one click.
- **Results** — leaderboard vs the baselines, reliability curves, regime breakdowns,
  side-by-side compares, with plain-English explanations of every metric.

The answer-key self-test gate runs before every launch — no LLM is called unless it passes.
First start only: the .bat installs the Python web dependencies (fastapi/uvicorn/httpx) and
builds the interface (needs Node.js from nodejs.org installed once).

## Setup

```bash
pip install -e .[dev,web]        # numpy/scipy + forecaster, pytest, web dashboard deps
cp .env.example .env             # then paste your OpenRouter API key into .env
python -m pytest tests/ -q       # 25 tests incl. the answer-key gate — must pass
```

## Run end-to-end

```bash
python -m delphi.cli run --out runs/forecasts.json   # generate + forecast + report
python -m delphi.cli run --max-steps 6 --window 60    # cheap smoke test
```

## Run the gate

```bash
python -m tests.test_answer_key   # 1M-step simulation vs. closed-form p_true, per regime
```

## Config

Every dial lives in `delphi/config.py` (`DEFAULT_CONFIG`): regimes (`mu`, `sigma`, `lambda_`),
the `transition_matrix`, global jump size (`jump_mu`, `jump_sigma`), `tie_rule`, `window`,
`prompt_mode`, `model`, `max_steps`, `path_length`, `seed`, `reasoning_effort`.
`AGING_CONFIG` is the opt-in world v2: semi-Markov regime dwell times (per-regime exit hazard
rising with age, saturating so the answer key stays exact), mean dwells matched to v1.
