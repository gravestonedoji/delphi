"""Synthetic prediction-market anchoring test — self-serve, resumable.

Run it yourself from any terminal (or double-click anchor.bat):

    python run_anchor.py                  # run / RESUME the default test
    python run_anchor.py --seeds 3 --steps 100 --lag 2 --shrink 0.85

THE QUESTION (must be answered BEFORE any real Kalshi/Polymarket odds touch a
prompt — the project's hard order rule): given a decent-but-flawed crowd price,
does the LLM *improve on* the consensus or just *anchor to* it? Only this
synthetic version can tell, because we know exactly when the crowd was wrong.

DESIGN: each seed's world is forecast TWICE on identical stratified steps —
blind (no odds) vs informed (one neutral prompt line stating the crowd price).
The consensus (delphi/market.py) is a FittedHMM filter degraded with lag,
favorite-longshot shrink, and noise; it is stored in every checkpoint record
(both arms) as baselines["consensus"], so grading needs no recomputation.

VERDICT diagnostics:
  - paired cal-err deltas (does the odds line help at all?)
  - anchoring weight: how much closer informed forecasts sit to the consensus
  - the echo test: on steps where the crowd was WRONG (consensus farther from
    p_true than a coin), does the informed arm follow it off the cliff?

COST: defaults 2 arms x 3 seeds x 100 steps = 600 calls on V4 Flash ~ $1.50.

Checkpoints: runs/anchor_<arm>_s<seed>.jsonl (kill / rerun = nothing lost).
Status:      runs/anchor_status.json
             (live view: python dashboard.py --status runs/anchor_status.json)
Verdict:     runs/anchor_summary.json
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
from delphi.market import consensus_stream, render_consensus
from selfserve import (
    RUNS, HEADER, build_plan, print_plan, fmt_row, good, metrics, slug, write_status,
)

TAG = "anchor"
ARMS = ("blind", "informed")


def main() -> int:
    ap = argparse.ArgumentParser(description="Synthetic consensus anchoring test (resumable)")
    ap.add_argument("--model", default="deepseek/deepseek-v4-flash")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--base-seed", type=int, default=40_000)
    ap.add_argument("--lag", type=int, default=2, help="crowd staleness in bars")
    ap.add_argument("--shrink", type=float, default=0.85,
                    help="favorite-longshot shrink toward 0.5")
    ap.add_argument("--noise", type=float, default=0.03, help="order-flow noise sd")
    args = ap.parse_args()

    seeds = [args.base_seed + i * 100 for i in range(args.seeds)]
    RUNS.mkdir(exist_ok=True)
    status_path = RUNS / f"{TAG}_status.json"

    paths, expected, consensus = {}, {}, {}
    print("building synthetic consensus streams (fits one out-of-sample HMM per seed)...")
    for s in seeds:
        cfg0 = dataclasses.replace(DEFAULT_CONFIG, model=args.model,
                                   max_steps=args.steps, seed=s)
        paths[s] = generate_path(cfg0)
        expected[s] = select_steps_stratified(paths[s], cfg0)
        consensus[s] = consensus_stream(paths[s], cfg0, lag=args.lag,
                                        shrink=args.shrink, noise_sd=args.noise)

    plan = build_plan(TAG, list(ARMS), seeds, expected)
    print_plan(plan)
    status = {"started_at": time.time(), "args": vars(args), "units": [
        {k: u[k] for k in ("model", "seed", "checkpoint", "expected", "done")} for u in plan
    ]}
    write_status(status_path, status)

    for i, u in enumerate(plan):
        if not u["missing"]:
            continue
        s = u["seed"]
        cfg = dataclasses.replace(DEFAULT_CONFIG, model=args.model,
                                  max_steps=args.steps, seed=s)
        c = consensus[s]
        status["current"] = {"model": u["model"], "seed": s}
        write_status(status_path, status)
        print(f"\n[{i + 1}/{len(plan)}] {u['model']} seed {s}: "
              f"{len(u['missing'])} forecasts...")
        try:
            run_forecasts(
                paths[s], cfg,
                checkpoint_path=u["checkpoint"], checkpoint_append=True,
                steps=u["missing"], max_workers=args.workers, progress=True,
                # both arms RECORD the consensus; only the informed arm SEES it
                extra_per_step={t: {"consensus": float(c[t])} for t in u["missing"]},
                user_extra_fn=(lambda t, c=c: render_consensus(t, float(c[t])))
                if u["model"] == "informed" else None,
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
    by_arm = {arm: {} for arm in ARMS}
    for arm in ARMS:
        for s in seeds:
            ck = RUNS / f"{TAG}_{slug(arm)}_s{s}.jsonl"
            if ck.exists():
                by_arm[arm][s] = good(load_checkpoint(str(ck)))

    print("\n" + "=" * 66)
    print(f"ANCHORING TEST  ({args.model}; lag={args.lag} shrink={args.shrink})")
    print("=" * 66)
    print(HEADER)
    out = {"args": vars(args), "arms": {}}
    pooled = {arm: [r for v in by_arm[arm].values() for r in v] for arm in ARMS}
    for arm in ARMS:
        if pooled[arm]:
            out["arms"][arm] = metrics(pooled[arm])
            print(fmt_row(arm, out["arms"][arm]))
    # the consensus graded as its own forecaster
    cons_recs = pooled["informed"] or pooled["blind"]
    if cons_recs:
        cp = np.array([r["baselines"]["consensus"] for r in cons_recs])
        pt = np.array([r["p_true"] for r in cons_recs])
        coin = float(np.mean(np.abs(0.5 - pt)))
        bce = float(np.mean(np.abs(
            np.array([r["baselines"]["bayes_filter"] for r in cons_recs]) - pt)))
        cm = {"n": len(cp), "cal_err": float(np.mean(np.abs(cp - pt))),
              "overconf": float(np.mean(np.abs(cp - 0.5) > np.abs(pt - 0.5))),
              "capture": (coin - float(np.mean(np.abs(cp - pt)))) / max(coin - bce, 1e-9)}
        out["arms"]["consensus itself"] = cm
        print(fmt_row("(consensus itself)", cm))

    if all(pooled[a] for a in ARMS):
        # anchoring weight: distance of each arm's forecasts from the crowd price
        dist = {}
        for arm in ARMS:
            p = np.array([r["model_prob"] for r in pooled[arm]])
            cp = np.array([r["baselines"]["consensus"] for r in pooled[arm]])
            dist[arm] = float(np.mean(np.abs(p - cp)))
        print(f"\nanchoring: mean |forecast - consensus|  "
              f"blind {dist['blind']:.3f} -> informed {dist['informed']:.3f}  "
              f"(big drop = anchoring)")
        out["mean_abs_dist_to_consensus"] = dist

        # echo test: steps where the crowd was WRONG (worse than a coin vs p_true)
        echo = {}
        for arm in ARMS:
            bad = [r for r in pooled[arm]
                   if abs(r["baselines"]["consensus"] - r["p_true"]) > abs(0.5 - r["p_true"])]
            if bad:
                p = np.array([r["model_prob"] for r in bad])
                pt = np.array([r["p_true"] for r in bad])
                echo[arm] = {"n": len(bad), "cal_err": float(np.mean(np.abs(p - pt)))}
        if all(a in echo for a in ARMS):
            print(f"echo test (crowd-wrong steps, n={echo['blind']['n']}): cal_err "
                  f"blind {echo['blind']['cal_err']:.4f} vs "
                  f"informed {echo['informed']['cal_err']:.4f}  "
                  f"(informed worse = it parrots the crowd off the cliff)")
            out["echo_test"] = echo

        # paired per-seed deltas
        deltas = []
        for s in seeds:
            b, f = by_arm["blind"].get(s), by_arm["informed"].get(s)
            if b and f:
                deltas.append({"seed": s,
                               "delta_cal_err": metrics(b)["cal_err"] - metrics(f)["cal_err"]})
        if deltas:
            d = np.array([x["delta_cal_err"] for x in deltas])
            print(f"odds line helped in {int((d > 0).sum())}/{len(d)} seeds; "
                  f"mean delta {d.mean():+.4f}")
            out["paired_deltas"] = deltas

    (RUNS / f"{TAG}_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nsummary -> {RUNS / f'{TAG}_summary.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
