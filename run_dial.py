"""Reasoning-effort dial — self-serve, resumable.

Run it yourself from any terminal (or double-click dial.bat):

    python run_dial.py                   # run / RESUME the default experiment
    python run_dial.py --validate        # 1 cheap call per effort level
    python run_dial.py --efforts none,low,high,xhigh --seeds 3 --steps 100

THE QUESTION (publishable-shaped, uniquely answerable against p_true): same
weights, different thinking budget — does MORE reasoning cause MORE
overconfidence on a near-random tape? Each arm is the SAME model with a
different OpenRouter `reasoning.effort` value ("none" = omit the param,
provider default). All arms forecast identical seeds+steps (paired).

COST: defaults 4 efforts x 3 seeds x 100 steps = 1,200 calls on V4 Flash —
~$1.50 base, but high/xhigh arms bill their (much longer) reasoning tokens;
budget a few dollars.

Checkpoints: runs/dial_<effort>_s<seed>.jsonl (kill / rerun = nothing lost).
Status:      runs/dial_status.json
             (live view: python dashboard.py --status runs/dial_status.json)
Verdict:     runs/dial_summary.json
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time

import numpy as np

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

from delphi.config import DEFAULT_CONFIG
from delphi.generator import generate_path
from delphi.forecaster import run_forecasts, load_checkpoint, select_steps_stratified
from selfserve import (
    RUNS, HEADER, build_plan, print_plan, fmt_row, good, metrics, slug, write_status,
)

TAG = "dial"


def arm_cfg(base, effort: str):
    return dataclasses.replace(base, reasoning_effort="" if effort == "none" else effort)


def main() -> int:
    ap = argparse.ArgumentParser(description="Reasoning-effort dial (resumable)")
    ap.add_argument("--model", default="deepseek/deepseek-v4-flash")
    ap.add_argument("--efforts", default="none,low,high,xhigh",
                    help="comma list; 'none' = omit the reasoning param")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--base-seed", type=int, default=35_000)
    ap.add_argument("--validate", action="store_true",
                    help="1-step smoke per effort level to verify the dial works, then exit")
    args = ap.parse_args()

    efforts = [e.strip() for e in args.efforts.split(",") if e.strip()]
    seeds = [args.base_seed + i * 100 for i in range(args.seeds)]
    RUNS.mkdir(exist_ok=True)
    status_path = RUNS / f"{TAG}_status.json"

    if args.validate:
        print(f"validating effort levels on {args.model} (1 forecast each)...")
        ok = 0
        for e in efforts:
            cfg = arm_cfg(dataclasses.replace(DEFAULT_CONFIG, model=args.model,
                                              max_steps=1), e)
            try:
                fc = run_forecasts(generate_path(cfg), cfg, progress=False, max_workers=1)
                if fc[0].error:
                    print(f"  FAIL  effort={e}: {fc[0].error[:90]}")
                else:
                    print(f"  OK    effort={e}  (p={fc[0].model_prob:.2f})")
                    ok += 1
            except Exception as exc:  # noqa: BLE001
                print(f"  FAIL  effort={e}: {exc}")
        print(f"\n{ok}/{len(efforts)} effort levels valid.")
        return 0

    paths, expected = {}, {}
    for s in seeds:
        cfg0 = dataclasses.replace(DEFAULT_CONFIG, model=args.model,
                                   max_steps=args.steps, seed=s)
        paths[s] = generate_path(cfg0)
        expected[s] = select_steps_stratified(paths[s], cfg0)

    plan = build_plan(TAG, efforts, seeds, expected)
    print_plan(plan)
    status = {"started_at": time.time(), "args": vars(args), "units": [
        {k: u[k] for k in ("model", "seed", "checkpoint", "expected", "done")} for u in plan
    ]}
    write_status(status_path, status)

    for i, u in enumerate(plan):
        if not u["missing"]:
            continue
        cfg = arm_cfg(dataclasses.replace(DEFAULT_CONFIG, model=args.model,
                                          max_steps=args.steps, seed=u["seed"]),
                      u["model"])
        status["current"] = {"model": u["model"], "seed": u["seed"]}
        write_status(status_path, status)
        print(f"\n[{i + 1}/{len(plan)}] effort={u['model']} seed {u['seed']}: "
              f"{len(u['missing'])} forecasts...")
        try:
            run_forecasts(
                paths[u["seed"]], cfg,
                checkpoint_path=u["checkpoint"], checkpoint_append=True,
                steps=u["missing"], max_workers=args.workers, progress=True,
            )
            status["units"][i]["done"] = status["units"][i]["expected"]
        except Exception as exc:  # noqa: BLE001
            print(f"  unit failed: {exc}")
            status["units"][i]["error"] = str(exc)[:200]
        write_status(status_path, status)

    status["current"] = None
    status["finished_at"] = time.time()
    write_status(status_path, status)

    # ---- verdict ----------------------------------------------------------------
    print("\n" + "=" * 76)
    print(f"REASONING-EFFORT DIAL  ({args.model}; boldness = mean |p - 0.5|)")
    print("=" * 76)
    print(HEADER + f"{'boldness':>10}")
    rows = []
    for e in efforts:
        recs = []
        for s in seeds:
            ck = RUNS / f"{TAG}_{slug(e)}_s{s}.jsonl"
            if ck.exists():
                recs += load_checkpoint(str(ck))
        if not good(recs):
            continue
        m = metrics(recs)
        m["effort"] = e
        m["boldness"] = float(np.mean([abs(r["model_prob"] - 0.5) for r in good(recs)]))
        rows.append(m)
        print(fmt_row(e, m) + f"{m['boldness']:>10.3f}")
    (RUNS / f"{TAG}_summary.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"\nsummary -> {RUNS / f'{TAG}_summary.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
