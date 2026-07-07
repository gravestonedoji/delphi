"""Run 3 learning cycles of 400 forecasts each, feeding lessons forward.

Each cycle uses a DIFFERENT seed -> a fresh, out-of-sample realization of the
world. Lessons distilled from cycle N's post-mortem are tested on cycle N+1's
never-before-seen tape, so improvement reflects generalizable skill, not
memorization of one path.

Per cycle: forecast 400 -> grade -> self-review -> distill lessons -> next cycle.
Writes runs/cycleN.json (+ .jsonl checkpoint), runs/lessonsN.txt, and a rolling
runs/cycles_summary.json so partial progress survives a credit-out / kill.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path as FsPath

from delphi.config import DEFAULT_CONFIG
from delphi.generator import generate_path
from delphi.forecaster import run_forecasts, forecasts_to_records
from delphi.report import build_report
from delphi.reflect import run_reflection, format_lessons

ap = argparse.ArgumentParser(description="Run N learning cycles, feeding lessons forward")
ap.add_argument("--cycles", type=int, default=3)
ap.add_argument("--steps", type=int, default=400, help="forecasts per cycle (max_steps)")
ap.add_argument("--stratify", action="store_true", help="oversample turbulent regimes (good for small steps)")
ap.add_argument("--base-seed", type=int, default=DEFAULT_CONFIG.seed)
ap.add_argument("--tag", default="cycle", help="output file prefix")
args = ap.parse_args()

N_CYCLES = args.cycles
BASE = dataclasses.replace(DEFAULT_CONFIG, max_steps=args.steps)
runs = FsPath("runs"); runs.mkdir(exist_ok=True)
print(f"plan: {N_CYCLES} cycles x {args.steps} forecasts, stratify={args.stratify}, tag={args.tag!r}")

summary = []
lessons_text = ""

for c in range(1, N_CYCLES + 1):
    tag = f"{args.tag}{c}"
    # fresh world each cycle: distinct seed -> out-of-sample tape
    cfg = dataclasses.replace(BASE, seed=args.base_seed + (c - 1))
    print(f"\n========== CYCLE {c}/{N_CYCLES}  (seed={cfg.seed}, fresh path) ==========")
    path = generate_path(cfg)
    if lessons_text:
        print(f"applying {lessons_text.count(chr(10))} lines of prior lessons")
    forecasts = run_forecasts(
        path, cfg,
        checkpoint_path=str(runs / f"{tag}.jsonl"),
        system_suffix=lessons_text,
        stratify=args.stratify,
    )
    records = forecasts_to_records(forecasts)
    (runs / f"{tag}.json").write_text(
        json.dumps({"config": dataclasses.asdict(cfg), "records": records}, indent=2),
        encoding="utf-8")

    report = build_report(records, cfg)
    rs = report.summary

    # self-review (one call); tolerate failure
    refl_block = {}
    agg = {}
    try:
        res = run_reflection(records, cfg, rs)
        agg, refl = res["aggregate"], res["reflection"]
        lessons_text = format_lessons(refl)
        (runs / f"{args.tag}_lessons{c}.txt").write_text(lessons_text, encoding="utf-8")
        refl_block = refl
    except Exception as exc:  # noqa: BLE001
        print(f"  reflection failed: {exc}")

    row = {
        "cycle": c,
        "n_errors": rs["n_errors"],
        "mean_cal_err": agg.get("mean_cal_err"),
        "frac_overconfident": agg.get("frac_overconfident"),
        "lucky_win_share": agg.get("lucky_win_share"),
        "outcome_tags": agg.get("tags"),
        "brier_model": rs["brier"]["model"],
        "brier_oracle": rs["brier"]["oracle_p_true"],
        "brier_coinflip": rs["brier"]["coin_flip"],
        "model_max_conf": rs["confidence"]["model_max_confidence"],
        "n_over_cap": rs["confidence"]["n_over_cap"],
        "calm_conf": rs["regime_slice"]["calm"]["avg_confidence"],
        "turb_conf": rs["regime_slice"]["turbulent"]["avg_confidence"],
        "calm_cal": rs["regime_slice"]["calm"]["avg_cal_err"],
        "turb_cal": rs["regime_slice"]["turbulent"]["avg_cal_err"],
        "turb_n": rs["regime_slice"]["turbulent"]["n"],
        "lessons": refl_block.get("lessons"),
        "overall_assessment": refl_block.get("overall_assessment"),
    }
    summary.append(row)
    (runs / f"{args.tag}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"  cycle {c}: cal_err={row['mean_cal_err']}, overconf={row['frac_overconfident']}, "
          f"brier={row['brier_model']:.4f}, lucky_win_share={row['lucky_win_share']}")

print("\n=================== CYCLES SUMMARY ===================")
hdr = (f"{'cycle':>5}{'cal_err':>10}{'overconf':>10}{'lucky_win':>11}{'brier':>9}"
       f"{'maxconf':>9}{'over_cap':>9}{'turb_conf':>10}{'turb_n':>8}")
print(hdr)
for r in summary:
    ce = f"{r['mean_cal_err']:.4f}" if r['mean_cal_err'] is not None else "  n/a"
    oc = f"{r['frac_overconfident']:.0%}" if r['frac_overconfident'] is not None else " n/a"
    lw = f"{r['lucky_win_share']:.0%}" if r['lucky_win_share'] is not None else " n/a"
    print(f"{r['cycle']:>5}{ce:>10}{oc:>10}{lw:>11}{r['brier_model']:>9.4f}"
          f"{r['model_max_conf']:>9.3f}{r['n_over_cap']:>9}{r['turb_conf']:>10.3f}{r['turb_n']:>8}")
print(f"\noracle(p_true) Brier floor: {summary[0]['brier_oracle']:.4f} | coin_flip: {summary[0]['brier_coinflip']:.4f}")
print("done.")
