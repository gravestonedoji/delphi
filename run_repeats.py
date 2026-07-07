"""Repeat the 3-cycle learning chain N times with different base seeds, then
average per cycle-position. This washes out seed-difficulty and regression-to-mean
so we can tell whether feeding lessons forward RELIABLY helps -- or whether a
single improving chain was just luck.

Each repetition: fresh out-of-sample path per cycle, lessons carried forward.
Writes runs/rep{r}_c{c}.jsonl checkpoints and a rolling runs/repeats_summary.json
(updated after every cycle) so a credit-out / kill leaves all finished work intact.
"""
from __future__ import annotations

import dataclasses
import json
from pathlib import Path as FsPath

import numpy as np

from delphi.config import DEFAULT_CONFIG
from delphi.generator import generate_path
from delphi.forecaster import run_forecasts, forecasts_to_records
from delphi.report import build_report
from delphi.reflect import run_reflection, format_lessons

REPS = 5
CYCLES = 3
STEPS = 50
BASE_SEEDS = [1000, 2000, 3000, 4000, 5000]  # spaced so per-cycle seeds never collide
BASE = dataclasses.replace(DEFAULT_CONFIG, max_steps=STEPS)
runs = FsPath("runs"); runs.mkdir(exist_ok=True)

rows = []  # one dict per (rep, cycle)

for r, base_seed in enumerate(BASE_SEEDS[:REPS], 1):
    print(f"\n############## REPETITION {r}/{REPS}  (base_seed={base_seed}) ##############")
    lessons_text = ""
    for c in range(1, CYCLES + 1):
        cfg = dataclasses.replace(BASE, seed=base_seed + (c - 1))
        print(f"  -- rep {r} cycle {c}/{CYCLES} (seed={cfg.seed}) --")
        path = generate_path(cfg)
        forecasts = run_forecasts(
            path, cfg,
            checkpoint_path=str(runs / f"rep{r}_c{c}.jsonl"),
            system_suffix=lessons_text,
            stratify=True,
            progress=False,
        )
        records = forecasts_to_records(forecasts)
        rs = build_report(records, cfg).summary

        from delphi.reflect import decompose, aggregate
        agg = aggregate(decompose(records))
        # self-review -> lessons for the next cycle (tolerate failure)
        try:
            res = run_reflection(records, cfg, rs)
            lessons_text = format_lessons(res["reflection"])
        except Exception as exc:  # noqa: BLE001
            print(f"     reflection failed: {exc}")

        rows.append({
            "rep": r, "cycle": c,
            "cal_err": agg["mean_cal_err"],
            "overconf": agg["frac_overconfident"],
            "lucky_win": agg["lucky_win_share"],
            "brier": rs["brier"]["model"],
            "brier_oracle": rs["brier"]["oracle_p_true"],
            "max_conf": rs["confidence"]["model_max_confidence"],
            "turb_conf": rs["regime_slice"]["turbulent"]["avg_confidence"],
            "calm_conf": rs["regime_slice"]["calm"]["avg_confidence"],
            "turb_cal": rs["regime_slice"]["turbulent"]["avg_cal_err"],
        })
        (runs / "repeats_summary.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
        print(f"     cal_err={agg['mean_cal_err']:.4f} overconf={agg['frac_overconfident']:.0%} "
              f"lucky={agg['lucky_win_share']:.0%} brier={rs['brier']['model']:.4f}")

# ---- aggregate across reps, per cycle position -------------------------------
def col(cyc, key):
    return np.array([r[key] for r in rows if r["cycle"] == cyc], dtype=float)

print("\n================= AVERAGED OVER", REPS, "REPETITIONS =================")
print(f"{'cycle':>5}{'cal_err (mean±sd)':>22}{'overconf':>10}{'lucky':>8}{'brier':>9}{'turb_conf':>11}")
for cyc in range(1, CYCLES + 1):
    ce = col(cyc, "cal_err"); oc = col(cyc, "overconf"); lw = col(cyc, "lucky_win")
    br = col(cyc, "brier"); tc = col(cyc, "turb_conf")
    print(f"{cyc:>5}{f'{ce.mean():.4f} ± {ce.std(ddof=1):.4f}':>22}"
          f"{oc.mean():>10.0%}{lw.mean():>8.0%}{br.mean():>9.4f}{tc.mean():>11.3f}")

# sign test: in how many reps did cycle 3 beat cycle 1 on calibration?
c1 = {r["rep"]: r["cal_err"] for r in rows if r["cycle"] == 1}
c3 = {r["rep"]: r["cal_err"] for r in rows if r["cycle"] == 3}
improved = sum(1 for rep in c1 if rep in c3 and c3[rep] < c1[rep])
deltas = [c1[rep] - c3[rep] for rep in c1 if rep in c3]
print(f"\ncycle3 better-calibrated than cycle1 in {improved}/{len(deltas)} repetitions")
print(f"mean improvement (cal_err c1 - c3): {np.mean(deltas):+.4f} ± {np.std(deltas, ddof=1):.4f}")
print(f"oracle Brier floor ~ {np.mean([r['brier_oracle'] for r in rows]):.4f}")
print("done.")
