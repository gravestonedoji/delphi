"""Measure how much the FittedHMM quant bar moves when the EM runs to strict
convergence instead of the production iters=100 truncation (summary.md §17).

MEASUREMENT ONLY: no defaults changed, no cached params rewritten. Trains two
quants on the SAME standard separate-seed 20k path (the FittedHMM.train
protocol), then grades both against p_true on fresh DEFAULT_CONFIG paths
alongside the coin and the OracleFilter ceiling, with the regrade_hmm.py
capture metric:

    capture = (coin_cal - fit_cal) / (coin_cal - bayes_cal)

Run:  python measure_em_convergence.py     (results also saved to
runs/em_convergence_check.json)
"""
from __future__ import annotations

import dataclasses
import json
import time
import warnings
from pathlib import Path as FsPath

import numpy as np

from delphi.config import DEFAULT_CONFIG
from delphi.generator import generate_path
from delphi.hmm import FittedHMM, OracleFilter, fit_hmm

TRAIN_LENGTH = 20_000
SEED_OFFSET = 999_983          # the FittedHMM.train protocol
CONVERGED_ITERS = 600          # cap high enough that every restart converges
EVAL_SEEDS = [1234, 51000, 51100, 51200, 51300,
              51400, 51500, 51600, 51700, 51800]

# ---------- 1) train both quants on the SAME standard training path ---------
tcfg = dataclasses.replace(DEFAULT_CONFIG, path_length=TRAIN_LENGTH,
                           seed=DEFAULT_CONFIG.seed + SEED_OFFSET)
rets_train = generate_path(tcfg).log_returns()
print(f"training path: seed {tcfg.seed}, {TRAIN_LENGTH} bars (FittedHMM.train protocol)")

arms = {}
for label, iters in (("default_100", 100), ("converged", CONVERGED_ITERS)):
    t0 = time.time()
    arms[label] = p = fit_hmm(rets_train, K=5, iters=iters)  # restarts=3, seed=0
    order = np.argsort(p.mu)
    print(f"  {label:<12} iters_cap={iters:<4} converged={str(p.converged):<5} "
          f"n_iter={p.n_iter:<4} loglik={p.loglik:.1f}  ({time.time() - t0:.0f}s)")
    print(f"               mu  (sorted): {np.round(p.mu[order], 5).tolist()}")
    print(f"               sig (sorted): {np.round(p.sig[order], 5).tolist()}")
assert arms["converged"].converged, "the high-cap arm must strictly converge"

with warnings.catch_warnings():
    warnings.simplefilter("ignore", RuntimeWarning)  # truncated fit warns, as designed
    fit_def = FittedHMM(arms["default_100"])
fit_conv = FittedHMM(arms["converged"])
print("(the default_100 quant trips the summary.md section-17 fit-health warning, as designed)")

# ---------- 2) grade both on fresh paths vs coin / Bayes ceiling ------------
bayes = OracleFilter(DEFAULT_CONFIG)
rows = []
print(f"\nper-seed cal err vs p_true, fresh {DEFAULT_CONFIG.path_length}-bar paths "
      f"(capture vs the Bayes ceiling in parens):")
print(f"{'seed':>6}{'coin':>9}{'bayes':>9}{'fit100':>19}{'fit_conv':>19}")
for seed in EVAL_SEEDS:
    cfg = dataclasses.replace(DEFAULT_CONFIG, seed=seed)
    path = generate_path(cfg)
    r = path.log_returns()
    pt = np.array([b.p_true_next for b in path.bars])
    cal = lambda p: float(np.mean(np.abs(p - pt)))
    coin = cal(np.full(len(pt), 0.5))
    bc = cal(bayes.filter_path(r))
    c_def = cal(fit_def.filter_path(r))
    c_conv = cal(fit_conv.filter_path(r))
    cap = lambda x: (coin - x) / max(coin - bc, 1e-9)
    rows.append(dict(seed=seed, coin=coin, bayes=bc, fit100=c_def, fit_conv=c_conv,
                     cap100=cap(c_def), cap_conv=cap(c_conv)))
    print(f"{seed:>6}{coin:>9.4f}{bc:>9.4f}{c_def:>11.4f} ({cap(c_def):>5.1%})"
          f"{c_conv:>11.4f} ({cap(c_conv):>5.1%})")

m = {k: float(np.mean([row[k] for row in rows]))
     for k in ("coin", "bayes", "fit100", "fit_conv")}
cap = lambda x: (m["coin"] - x) / (m["coin"] - m["bayes"])
wins = sum(row["fit_conv"] < row["fit100"] for row in rows)
print("-" * 72)
print(f"POOLED ({len(EVAL_SEEDS)} seeds x {DEFAULT_CONFIG.path_length} bars): "
      f"coin {m['coin']:.4f} | bayes {m['bayes']:.4f} | "
      f"fit100 {m['fit100']:.4f} ({cap(m['fit100']):.1%}) | "
      f"converged {m['fit_conv']:.4f} ({cap(m['fit_conv']):.1%})")
print(f"converged fit better on {wins}/{len(EVAL_SEEDS)} seeds; "
      f"capture delta {cap(m['fit_conv']) - cap(m['fit100']):+.1%} "
      f"(cal-err delta {m['fit_conv'] - m['fit100']:+.5f})")

out = FsPath("runs/em_convergence_check.json")
out.write_text(json.dumps({
    "train": {label: {"converged": p.converged, "n_iter": p.n_iter,
                      "loglik": p.loglik, "mu": p.mu.tolist(), "sig": p.sig.tolist()}
              for label, p in arms.items()},
    "eval_seeds": EVAL_SEEDS, "rows": rows, "pooled": m,
    "pooled_capture": {"fit100": cap(m["fit100"]), "fit_conv": cap(m["fit_conv"])},
}, indent=2), encoding="utf-8")
print(f"saved -> {out}")
