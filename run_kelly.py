"""Kelly betting report over all saved Delphi runs (offline, free).

Five bettors place the SAME sequence of even-money bets, sized by their own
stated probabilities (full Kelly):

  raw_llm    -- the LLM's probabilities as logged
  iso_llm    -- the LLM corrected by isotonic calibration, CROSS-FITTED:
                cycles' correction is trained only on fast runs and vice versa,
                so every corrected probability is out-of-sample
  bayes      -- the Hamilton/Bayes filter (true physics, no regime knowledge)
  oracle     -- p_true itself (the cheating upper bound)
  coin       -- 0.50 always = never bets, bankroll stays at 1.0 (the floor)

Each run (one path) is its own bankroll history starting at 1.0; we report
per-run finals and the pooled mean log-growth per bet.
"""
from __future__ import annotations

import json
from pathlib import Path as FsPath

import numpy as np

from delphi.calibrate import IsotonicCalibrator
from delphi.config import Config, Regime
from delphi.generator import generate_path
from delphi.hmm import OracleFilter
from delphi.kelly import bankroll_path, evaluate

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


def load(fname: str):
    payload = json.loads((RUNS / fname).read_text(encoding="utf-8"))
    recs = [r for r in payload["records"] if not r.get("error")]
    return cfg_from_dict(payload["config"]), recs


groups = {
    "cycles": ["cycle1.json", "cycle2.json", "cycle3.json"],
    "fast": ["fast1.json", "fast2.json", "fast3.json"],
}

# cross-fitted calibrators: corrected probs for each group are trained on the OTHER
train_recs = {g: [r for f in fs for r in load(f)[1]] for g, fs in groups.items()}
calibrators = {
    "cycles": IsotonicCalibrator.fit(train_recs["fast"]),
    "fast": IsotonicCalibrator.fit(train_recs["cycles"]),
}

bayes_cache: dict = {}
rows = []
pooled = {k: {"logsum": 0.0, "n": 0} for k in ("raw_llm", "iso_llm", "bayes", "oracle")}

print(f"{'run':<10}{'n':>5} | final bankroll (start 1.0):"
      f"{'raw_llm':>12}{'iso_llm':>12}{'bayes':>12}{'oracle':>12}")
print("-" * 75)

for group, files in groups.items():
    for f in files:
        cfg, recs = load(f)
        steps = np.array([r["step"] for r in recs])
        outcomes = np.array([r["realized_outcome"] for r in recs])
        p_raw = np.array([r["model_prob"] for r in recs])
        p_true = np.array([r["p_true"] for r in recs])
        p_iso = calibrators[group].apply(p_raw)

        key = (cfg.seed, cfg.path_length)
        if key not in bayes_cache:
            path = generate_path(cfg)
            bayes_cache[key] = OracleFilter(cfg).filter_path(path.log_returns())
        p_bayes = bayes_cache[key][steps]

        finals = {}
        for name, p in (("raw_llm", p_raw), ("iso_llm", p_iso),
                        ("bayes", p_bayes), ("oracle", p_true)):
            res = evaluate(p, outcomes)
            finals[name] = res
            pooled[name]["logsum"] += np.log(max(res.final_bankroll, 1e-300))
            pooled[name]["n"] += len(recs)

        print(f"{f.replace('.json',''):<10}{len(recs):>5} |"
              f"{finals['raw_llm'].final_bankroll:>12.4f}"
              f"{finals['iso_llm'].final_bankroll:>12.4f}"
              f"{finals['bayes'].final_bankroll:>12.4f}"
              f"{finals['oracle'].final_bankroll:>12.4f}")
        rows.append({"run": f, "n": len(recs),
                     **{k: v.final_bankroll for k, v in finals.items()},
                     "avg_bet": {k: v.avg_bet_fraction for k, v in finals.items()},
                     "max_dd": {k: v.max_drawdown for k, v in finals.items()}})

print("-" * 75)
print("\nPooled growth per bet (and what 100 bets would do to $1):")
for name, d in pooled.items():
    g = d["logsum"] / d["n"]
    print(f"  {name:<10} {g:+.5f} log/bet   -> $1 becomes ${np.exp(100 * g):,.2f} after 100 bets")
print("  coin       +0.00000 log/bet   -> $1 stays  $1.00 (never bets)")

avg_bet = {k: float(np.mean([r['avg_bet'][k] for r in rows])) for k in pooled}
worst_dd = {k: float(min(r['max_dd'][k] for r in rows)) for k in pooled}
print("\nAverage bet size (fraction of bankroll) and worst drawdown:")
for k in pooled:
    print(f"  {k:<10} bets {avg_bet[k]:.1%} of bankroll on average   worst drawdown {worst_dd[k]:+.1%}")

(RUNS / "kelly_report.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
print(f"\ndetail -> {RUNS / 'kelly_report.json'}")
