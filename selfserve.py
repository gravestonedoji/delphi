"""Shared plumbing for the self-serve experiment runners (run_haiku_stack.py,
run_dial.py, run_anchor.py). Same contract as run_showdown.py:

  - every forecast checkpoints to runs/<tag>_<arm>_s<seed>.jsonl immediately;
  - rerunning the same command SKIPS finished units and TOPS UP partial ones;
  - status goes to runs/<tag>_status.json in the dashboard.py format
    (watch it live with:  python dashboard.py --status runs/<tag>_status.json).

Launched from the USER's own terminal so a recycled Claude session can't kill it.
"""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path as FsPath

import numpy as np

from delphi.calibrate import IsotonicCalibrator
from delphi.forecaster import load_checkpoint

RUNS = FsPath("runs")


def slug(s: str) -> str:
    return re.sub(r"[^a-zA-Z0-9.-]+", "_", s)


def write_status(status_path: FsPath, payload: dict) -> None:
    payload["updated_at"] = time.time()
    payload["pid"] = os.getpid()
    status_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def build_plan(tag: str, arms: list[str], seeds: list[int],
               expected_steps: dict[int, list[int]]) -> list[dict]:
    """One unit per (arm, seed), with resume detection from the checkpoint.
    The unit's 'model' field carries the arm label so dashboard.py renders it."""
    plan = []
    for s in seeds:
        for arm in arms:
            ck = RUNS / f"{tag}_{slug(arm)}_s{s}.jsonl"
            done = {r["step"] for r in load_checkpoint(str(ck))} if ck.exists() else set()
            missing = [t for t in expected_steps[s] if t not in done]
            plan.append({
                "model": arm, "seed": s, "checkpoint": str(ck),
                "expected": len(expected_steps[s]),
                "done": len(expected_steps[s]) - len(missing),
                "missing": missing,
            })
    return plan


def print_plan(plan: list[dict]) -> None:
    total = sum(u["expected"] for u in plan)
    already = sum(u["done"] for u in plan)
    print(f"plan: {len(plan)} units, {total} forecasts "
          f"({already} already done, {total - already} to go)")
    for u in plan:
        state = "DONE" if not u["missing"] else f"{u['done']}/{u['expected']}"
        print(f"  {u['model']:<28} seed {u['seed']}  {state}")


def good(recs: list[dict]) -> list[dict]:
    return [r for r in recs if not r.get("error")]


def metrics(recs: list[dict]) -> dict:
    """Raw answer-key metrics for a record set: cal err vs p_true, overconfidence
    rate, and capture = share of the readable (coin -> Bayes ceiling) signal."""
    recs = good(recs)
    p = np.array([r["model_prob"] for r in recs])
    pt = np.array([r["p_true"] for r in recs])
    bay = np.array([r["baselines"]["bayes_filter"] for r in recs])
    coin = float(np.mean(np.abs(0.5 - pt)))
    ce = float(np.mean(np.abs(p - pt)))
    bce = float(np.mean(np.abs(bay - pt)))
    return {
        "n": len(recs), "cal_err": ce,
        "overconf": float(np.mean(np.abs(p - 0.5) > np.abs(pt - 0.5))),
        "capture": (coin - ce) / max(coin - bce, 1e-9),
        "coin_err": coin, "bayes_err": bce,
    }


def loso_iso_metrics(by_seed: dict[int, list[dict]]) -> dict:
    """The free 'math' arm: leave-one-seed-out isotonic (fit on realized outcomes,
    honest) applied to each held-out seed, then graded vs p_true. CAVEAT: needs
    enough training data per fold — at <~1,000 pooled forecasts the calibrator
    overfits noise and can HURT (showdown §12); read these numbers with that in mind."""
    errs, ps, pts, bays = [], [], [], []
    for s, recs in by_seed.items():
        train = [r for s2, v in by_seed.items() if s2 != s for r in v]
        cal = IsotonicCalibrator.fit(train, target="realized_outcome")
        te = good(recs)
        p = cal.apply([r["model_prob"] for r in te])
        pt = np.array([r["p_true"] for r in te])
        errs.append(np.abs(p - pt))
        ps.append(p); pts.append(pt)
        bays.append(np.array([r["baselines"]["bayes_filter"] for r in te]))
    p = np.concatenate(ps); pt = np.concatenate(pts); bay = np.concatenate(bays)
    coin = float(np.mean(np.abs(0.5 - pt)))
    ce = float(np.concatenate(errs).mean())
    bce = float(np.mean(np.abs(bay - pt)))
    return {
        "n": len(p), "cal_err": ce,
        "overconf": float(np.mean(np.abs(p - 0.5) > np.abs(pt - 0.5))),
        "capture": (coin - ce) / max(coin - bce, 1e-9),
        "coin_err": coin, "bayes_err": bce,
    }


def fmt_row(label: str, m: dict) -> str:
    return (f"{label:<28}{m['n']:>6}{m['cal_err']:>10.4f}"
            f"{m['overconf']:>10.0%}{m['capture']:>10.0%}")


HEADER = f"{'arm':<28}{'n':>6}{'cal_err':>10}{'overconf':>10}{'capture':>10}"
