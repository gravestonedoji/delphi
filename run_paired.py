"""Paired-seed test of a lessons file (or any prompt treatment).

Each seed's world is run TWICE on identical steps: control arm (no lessons) vs
treatment arm (lessons injected). Pairing on the same path removes path-difficulty
luck, which single chains cannot do. The verdict is the distribution of per-seed
deltas: mean +/- sd of (control - treatment) calibration error, plus a sign test.

Also maintains runs/lessons_library.json: each tested lessons file gets a recorded
verdict, so only validated lessons accumulate into future treatments.

Cost: seeds x 2 x steps LLM calls. Run only with explicit user approval.
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
from pathlib import Path as FsPath

import numpy as np

from delphi.config import DEFAULT_CONFIG
from delphi.generator import generate_path
from delphi.forecaster import run_forecasts, forecasts_to_records
from delphi.reflect import decompose, aggregate

ap = argparse.ArgumentParser(description="Paired-seed lessons test")
ap.add_argument("--seeds", type=int, default=25)
ap.add_argument("--steps", type=int, default=200)
ap.add_argument("--lessons", required=True, help="lessons txt file = the treatment")
ap.add_argument("--model", default=None, help="OpenRouter model id override")
ap.add_argument("--workers", type=int, default=8, help="concurrent LLM calls")
ap.add_argument("--base-seed", type=int, default=10_000)
ap.add_argument("--seed-stride", type=int, default=100)
ap.add_argument("--tag", default="paired")
args = ap.parse_args()

lessons_text = FsPath(args.lessons).read_text(encoding="utf-8")
lessons_id = hashlib.sha1(lessons_text.encode()).hexdigest()[:10]
overrides = {"max_steps": args.steps}
if args.model:
    overrides["model"] = args.model
BASE = dataclasses.replace(DEFAULT_CONFIG, **overrides)
runs = FsPath("runs"); runs.mkdir(exist_ok=True)

print(f"paired test: {args.seeds} seeds x 2 arms x {args.steps} steps "
      f"({args.seeds * 2 * args.steps} LLM calls) | treatment={args.lessons} ({lessons_id})")

rows = []
for i in range(args.seeds):
    seed = args.base_seed + i * args.seed_stride
    cfg = dataclasses.replace(BASE, seed=seed)
    path = generate_path(cfg)
    rec = {"seed": seed}
    for arm, suffix in (("control", ""), ("treatment", lessons_text)):
        forecasts = run_forecasts(
            path, cfg,
            checkpoint_path=str(runs / f"{args.tag}_s{seed}_{arm}.jsonl"),
            system_suffix=suffix,
            stratify=True,
            progress=False,
            max_workers=args.workers,
        )
        records = forecasts_to_records(forecasts)
        agg = aggregate(decompose(records))
        p = np.array([r["model_prob"] for r in records if not r.get("error")])
        pt = np.array([r["p_true"] for r in records if not r.get("error")])
        o = np.array([r["realized_outcome"] for r in records if not r.get("error")])
        rec[arm] = {
            "cal_err": agg["mean_cal_err"],
            "overconf": agg["frac_overconfident"],
            "brier": float(np.mean((p - o) ** 2)),
            "brier_oracle": float(np.mean((pt - o) ** 2)),
            "n_errors": sum(1 for r in records if r.get("error")),
        }
        print(f"  seed {seed} {arm:<10} cal_err={rec[arm]['cal_err']:.4f} "
              f"overconf={rec[arm]['overconf']:.0%} brier={rec[arm]['brier']:.4f}")
    rec["delta_cal_err"] = rec["control"]["cal_err"] - rec["treatment"]["cal_err"]  # >0 = lessons helped
    rows.append(rec)
    (runs / f"{args.tag}_summary.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")

# ---- paired verdict ----------------------------------------------------------
d = np.array([r["delta_cal_err"] for r in rows])
helped = int((d > 0).sum())
print("\n=================== PAIRED VERDICT ===================")
print(f"lessons helped in {helped}/{len(d)} seeds (sign test)")
print(f"mean improvement in cal_err: {d.mean():+.4f} +/- {d.std(ddof=1):.4f} "
      f"(SE {d.std(ddof=1)/np.sqrt(len(d)):.4f})")
co = np.array([r["control"]["overconf"] for r in rows])
to = np.array([r["treatment"]["overconf"] for r in rows])
print(f"overconfident: control {co.mean():.0%} -> treatment {to.mean():.0%}")

# ---- lesson library ----------------------------------------------------------
lib_path = runs / "lessons_library.json"
lib = json.loads(lib_path.read_text(encoding="utf-8")) if lib_path.exists() else []
lib.append({
    "lessons_file": args.lessons,
    "lessons_sha": lessons_id,
    "seeds": len(d),
    "steps": args.steps,
    "helped_in": helped,
    "mean_delta_cal_err": float(d.mean()),
    "se": float(d.std(ddof=1) / np.sqrt(len(d))),
    "verdict": "PASS" if (helped >= int(0.7 * len(d)) and d.mean() > 0) else "FAIL",
})
lib_path.write_text(json.dumps(lib, indent=2), encoding="utf-8")
print(f"verdict recorded -> {lib_path}")
print("done.")
