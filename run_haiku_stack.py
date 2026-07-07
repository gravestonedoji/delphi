"""Haiku 4.5 correction-stack paired test — self-serve, resumable.

Run it yourself from any terminal (or double-click haiku_stack.bat):

    python run_haiku_stack.py              # run / RESUME the default test
    python run_haiku_stack.py --seeds 5 --steps 100

THE QUESTION: the showdown (summary.md §12) found raw Haiku 4.5 captures ~41% of
the readable signal — already near corrected Flash (lessons+math, 51%). Does the
deployment recipe (coach AND calibrate) push Haiku toward the Bayes ceiling, and
does corrected Haiku beat corrected Flash? That decides which model Pythia-bound
work should subsidize.

DESIGN: each seed's world is forecast TWICE on identical stratified steps —
control vs lessons (default runs/lessons2.txt, the 10/10-seeds PASS treatment
from the paired race; written by V4 Pro, known to transfer across models). The
"math" arms are free post-hoc: leave-one-seed-out isotonic on each arm, giving
the same 4-arm table as §8 (control / lessons / math / lessons+math).

COST: defaults 5 seeds x 2 arms x 100 steps = 1,000 Haiku calls ~ $10 (Haiku is
~10x Flash — that price gap is exactly what this test must justify).

Checkpoints: runs/haiku_stack_<arm>_s<seed>.jsonl (kill / rerun = nothing lost).
Status:      runs/haiku_stack_status.json
             (live view: python dashboard.py --status runs/haiku_stack_status.json)
Verdict:     runs/haiku_stack_summary.json
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path as FsPath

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
    RUNS, HEADER, build_plan, print_plan, fmt_row, good, loso_iso_metrics,
    metrics, slug, write_status,
)

TAG = "haiku_stack"
ARMS = ("control", "lessons")


def main() -> int:
    ap = argparse.ArgumentParser(description="Haiku correction-stack paired test (resumable)")
    ap.add_argument("--model", default="anthropic/claude-haiku-4.5")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--base-seed", type=int, default=30_000)
    ap.add_argument("--lessons", default="runs/lessons2.txt",
                    help="the validated treatment from the paired race")
    args = ap.parse_args()

    lessons_text = FsPath(args.lessons).read_text(encoding="utf-8")
    seeds = [args.base_seed + i * 100 for i in range(args.seeds)]
    RUNS.mkdir(exist_ok=True)
    status_path = RUNS / f"{TAG}_status.json"

    # identical stratified steps for both arms of a seed (paired by construction)
    paths, expected = {}, {}
    for s in seeds:
        cfg0 = dataclasses.replace(DEFAULT_CONFIG, model=args.model,
                                   max_steps=args.steps, seed=s)
        paths[s] = generate_path(cfg0)
        expected[s] = select_steps_stratified(paths[s], cfg0)

    plan = build_plan(TAG, list(ARMS), seeds, expected)
    print_plan(plan)
    status = {"started_at": time.time(), "args": vars(args), "units": [
        {k: u[k] for k in ("model", "seed", "checkpoint", "expected", "done")} for u in plan
    ]}
    write_status(status_path, status)

    for i, u in enumerate(plan):
        if not u["missing"]:
            continue
        cfg = dataclasses.replace(DEFAULT_CONFIG, model=args.model,
                                  max_steps=args.steps, seed=u["seed"])
        status["current"] = {"model": u["model"], "seed": u["seed"]}
        write_status(status_path, status)
        print(f"\n[{i + 1}/{len(plan)}] {u['model']} seed {u['seed']}: "
              f"{len(u['missing'])} forecasts...")
        try:
            run_forecasts(
                paths[u["seed"]], cfg,
                checkpoint_path=u["checkpoint"], checkpoint_append=True,
                steps=u["missing"], max_workers=args.workers, progress=True,
                system_suffix=lessons_text if u["model"] == "lessons" else "",
            )
            status["units"][i]["done"] = status["units"][i]["expected"]
        except Exception as exc:  # noqa: BLE001 — one bad unit must not kill the rest
            print(f"  unit failed: {exc}")
            status["units"][i]["error"] = str(exc)[:200]
        write_status(status_path, status)

    status["current"] = None
    status["finished_at"] = time.time()
    write_status(status_path, status)

    # ---- verdict (same 4-arm table as the Flash paired race, §8) ---------------
    by_arm = {}
    for arm in ARMS:
        by_arm[arm] = {s: load_checkpoint(str(RUNS / f"{TAG}_{slug(arm)}_s{s}.jsonl"))
                       for s in seeds
                       if (RUNS / f"{TAG}_{slug(arm)}_s{s}.jsonl").exists()}

    print("\n" + "=" * 66)
    print(f"HAIKU CORRECTION STACK  ({args.model})")
    print("=" * 66)
    print(HEADER)
    rows = {}
    for arm in ARMS:
        pooled = [r for v in by_arm[arm].values() for r in v]
        if not good(pooled):
            continue
        rows[arm] = metrics(pooled)
        print(fmt_row(arm, rows[arm]))
    for arm, label in (("control", "math (LOSO isotonic)"), ("lessons", "lessons + math")):
        if len(by_arm.get(arm, {})) >= 2:
            rows[label] = loso_iso_metrics(by_arm[arm])
            print(fmt_row(label, rows[label]))
    if rows:
        anym = next(iter(rows.values()))
        print(fmt_row("(coin)", {"n": anym["n"], "cal_err": anym["coin_err"],
                                 "overconf": 0.0, "capture": 0.0}))
        print(fmt_row("(Bayes ceiling)", {"n": anym["n"], "cal_err": anym["bayes_err"],
                                          "overconf": 0.0, "capture": 1.0}))
    print("NOTE: LOSO isotonic needs ~1,000+ pooled forecasts to be trustworthy; "
          "below that it can overfit (showdown showed this at n=300).")

    # paired per-seed deltas, control vs lessons (raw arms — the clean sign test)
    deltas = []
    for s in seeds:
        c, l = by_arm["control"].get(s), by_arm["lessons"].get(s)
        if c and l and good(c) and good(l):
            deltas.append({"seed": s,
                           "delta_cal_err": metrics(c)["cal_err"] - metrics(l)["cal_err"]})
    if deltas:
        d = np.array([x["delta_cal_err"] for x in deltas])
        helped = int((d > 0).sum())
        se = d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else float("nan")
        print(f"\nlessons helped in {helped}/{len(d)} seeds; "
              f"mean delta {d.mean():+.4f} (SE {se:.4f})")

    out = {"model": args.model, "lessons": args.lessons, "seeds": seeds,
           "arms": rows, "paired_deltas": deltas}
    (RUNS / f"{TAG}_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nsummary -> {RUNS / f'{TAG}_summary.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
