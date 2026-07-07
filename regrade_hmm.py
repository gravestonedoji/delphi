"""Validate the HMM filters, then re-grade all saved LLM runs against them.

Validation (gate-spirit, offline, free):
  - OracleFilter on a fresh path: calibration error vs p_true must crush the coin.
  - FittedHMM trained on a separate-seed path must land close to the OracleFilter.

Re-grade: for every saved forecasts file, recompute the filters' probabilities at
the same steps (point-in-time) and report LLM vs coin vs fitted-quant vs Bayes
ceiling -- including the headline: % of readable signal captured,
   capture = (coin_cal_err - X_cal_err) / (coin_cal_err - bayes_cal_err).
"""
from __future__ import annotations

import json
from pathlib import Path as FsPath

import numpy as np

from delphi.config import Config, Regime, DEFAULT_CONFIG
from delphi.generator import generate_path
from delphi.hmm import OracleFilter, FittedHMM

RUNS = FsPath("runs")


def cfg_from_dict(d: dict) -> Config:
    return Config(
        regimes=[Regime(**r) for r in d["regimes"]],
        transition_matrix=d["transition_matrix"],
        jump_mu=d["jump_mu"], jump_sigma=d["jump_sigma"],
        tie_rule=d["tie_rule"], window=d["window"], prompt_mode=d["prompt_mode"],
        model=d["model"], max_steps=d["max_steps"],
        path_length=d["path_length"], seed=d["seed"],
    )


# ---------- 1) validation --------------------------------------------------
print("=== VALIDATION (default world, fresh path) ===")
path = generate_path(DEFAULT_CONFIG)
rets = path.log_returns()
p_true = np.array([b.p_true_next for b in path.bars])

bayes_p = OracleFilter(DEFAULT_CONFIG).filter_path(rets)
print("training fitted HMM on a separate 20k-bar path (EM, ~a minute) ...")
fitted = FittedHMM.train(DEFAULT_CONFIG)
fit_p = fitted.filter_path(rets)

coin_cal = float(np.mean(np.abs(0.5 - p_true)))
bayes_cal = float(np.mean(np.abs(bayes_p - p_true)))
fit_cal = float(np.mean(np.abs(fit_p - p_true)))
print(f"  cal err vs p_true:  coin {coin_cal:.4f} | bayes_filter {bayes_cal:.4f} | fitted_hmm {fit_cal:.4f}")
print(f"  bayes captures {(coin_cal - bayes_cal) / coin_cal:.0%} of the coin's error; "
      f"fitted reaches {(coin_cal - fit_cal) / max(coin_cal - bayes_cal, 1e-9):.0%} of the bayes ceiling")

# ---------- 2) re-grade saved LLM runs -------------------------------------
files = [f for f in sorted(RUNS.glob("*.json"))
         if f.name.startswith(("cycle", "fast")) and f.name[-6].isdigit()]
print(f"\n=== RE-GRADE {len(files)} SAVED RUNS (same steps, point-in-time) ===")
print(f"{'file':<14}{'n':>5}{'coin':>8}{'LLM':>8}{'fitted':>8}{'bayes':>8}{'LLM%':>7}{'fit%':>7}")

all_rows = []
filters_cache: dict = {}
for f in files:
    payload = json.loads(f.read_text(encoding="utf-8"))
    cfg = cfg_from_dict(payload["config"])
    recs = [r for r in payload["records"] if not r.get("error")]
    if not recs:
        continue
    key = (cfg.seed, cfg.path_length)
    if key not in filters_cache:
        p = generate_path(cfg)
        r_ = p.log_returns()
        filters_cache[key] = (OracleFilter(cfg).filter_path(r_), fitted.filter_path(r_))
    bayes_all, fit_all = filters_cache[key]

    steps = np.array([r["step"] for r in recs])
    pt = np.array([r["p_true"] for r in recs])
    llm = np.array([r["model_prob"] for r in recs])
    coin = float(np.mean(np.abs(0.5 - pt)))
    lc = float(np.mean(np.abs(llm - pt)))
    fc = float(np.mean(np.abs(fit_all[steps] - pt)))
    bc = float(np.mean(np.abs(bayes_all[steps] - pt)))
    cap = lambda x: (coin - x) / max(coin - bc, 1e-9)
    print(f"{f.name:<14}{len(recs):>5}{coin:>8.4f}{lc:>8.4f}{fc:>8.4f}{bc:>8.4f}"
          f"{cap(lc):>7.0%}{cap(fc):>7.0%}")
    all_rows.append((len(recs), coin, lc, fc, bc))

if all_rows:
    n = sum(r[0] for r in all_rows)
    w = lambda i: sum(r[0] * r[i] for r in all_rows) / n
    coin, lc, fc, bc = w(1), w(2), w(3), w(4)
    print("-" * 65)
    print(f"{'WEIGHTED ALL':<14}{n:>5}{coin:>8.4f}{lc:>8.4f}{fc:>8.4f}{bc:>8.4f}"
          f"{(coin-lc)/max(coin-bc,1e-9):>7.0%}{(coin-fc)/max(coin-bc,1e-9):>7.0%}")
    print(f"\nHEADLINE: of the readable signal in the tape, the LLM captured "
          f"{(coin-lc)/max(coin-bc,1e-9):.0%}; a fitted statistical model captures "
          f"{(coin-fc)/max(coin-bc,1e-9):.0%} -- at zero cost.")
