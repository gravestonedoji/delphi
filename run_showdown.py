"""Multi-model showdown — self-serve, resumable, Claude-independent.

Run it yourself from any terminal (or double-click showdown.bat):

    python run_showdown.py                 # run / RESUME the default showdown
    python run_showdown.py --validate      # 1 cheap call per model: check ids work
    python run_showdown.py --steps 100 --seeds 3
    python run_showdown.py --models showdown_models.txt

Every model forecasts the SAME seeds on the SAME steps (paired across models, so
the comparison is fair). Each (model, seed) unit checkpoints to
runs/showdown_<model>_s<seed>.jsonl after every single forecast, and the runner
SKIPS finished work and TOPS UP partial work on restart — kill it anytime, rerun
the same command, nothing is lost. Progress/status goes to
runs/showdown_status.json for dashboard.py.

Cost ballpark (defaults: 5 models x 3 seeds x 100 steps = 1,500 calls): roughly
$4 total — Haiku is ~$0.01/call, the others ~$0.001/call, Llama free.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import re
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
from delphi.forecaster import (
    run_forecasts, forecasts_to_records, load_checkpoint, select_steps_stratified,
)

RUNS = FsPath("runs")
STATUS = RUNS / "showdown_status.json"

DEFAULT_MODELS = [
    "deepseek/deepseek-v4-flash",        # incumbent (reasoning, cheap)
    "anthropic/claude-haiku-4.5",        # literature's best-calibrated
    "deepseek/deepseek-v3.2",            # non-reasoning contrast, same lab
    "moonshotai/kimi-k2-0905",           # known-overconfident NEGATIVE CONTROL
    "meta-llama/llama-3.3-70b-instruct:free",  # free tier
]


def slug(model: str) -> str:
    return re.sub(r"[^a-zA-Z0-9.-]+", "_", model)


def read_models(path: str | None) -> list[str]:
    if not path:
        return DEFAULT_MODELS
    out = []
    for line in FsPath(path).read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            out.append(line)
    return out


def write_status(payload: dict) -> None:
    payload["updated_at"] = time.time()
    payload["pid"] = os.getpid()
    STATUS.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description="Multi-model showdown (resumable)")
    ap.add_argument("--models", default=None, help="txt file with one model id per line")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--base-seed", type=int, default=20_000)
    ap.add_argument("--validate", action="store_true",
                    help="1-step smoke per model to verify ids, then exit")
    args = ap.parse_args()

    models = read_models(args.models)
    seeds = [args.base_seed + i * 100 for i in range(args.seeds)]
    RUNS.mkdir(exist_ok=True)

    if args.validate:
        print("validating model ids (1 forecast each)...")
        ok = []
        for m in models:
            cfg = dataclasses.replace(DEFAULT_CONFIG, model=m, max_steps=1)
            try:
                path = generate_path(cfg)
                fc = run_forecasts(path, cfg, progress=False, max_workers=1)
                bad = [f for f in fc if f.error]
                if bad:
                    print(f"  FAIL  {m}: {bad[0].error[:90]}")
                else:
                    print(f"  OK    {m}  (p={fc[0].model_prob:.2f})")
                    ok.append(m)
            except Exception as exc:  # noqa: BLE001
                print(f"  FAIL  {m}: {exc}")
        print(f"\n{len(ok)}/{len(models)} models valid.")
        return 0

    # ---- build the work plan (with resume detection) -------------------------
    plan = []
    paths = {}
    for s in seeds:
        cfg0 = dataclasses.replace(DEFAULT_CONFIG, max_steps=args.steps, seed=s)
        paths[s] = generate_path(cfg0)
        expected = select_steps_stratified(paths[s], cfg0)
        for m in models:
            ck = RUNS / f"showdown_{slug(m)}_s{s}.jsonl"
            done_steps = {r["step"] for r in load_checkpoint(str(ck))} if ck.exists() else set()
            missing = [t for t in expected if t not in done_steps]
            plan.append({
                "model": m, "seed": s, "checkpoint": str(ck),
                "expected": len(expected), "done": len(expected) - len(missing),
                "missing": missing,
            })

    total = sum(u["expected"] for u in plan)
    already = sum(u["done"] for u in plan)
    print(f"plan: {len(models)} models x {len(seeds)} seeds x ~{args.steps} steps "
          f"= {total} forecasts ({already} already done, {total - already} to go)")
    for u in plan:
        state = "DONE" if not u["missing"] else f"{u['done']}/{u['expected']}"
        print(f"  {u['model']:<42} seed {u['seed']}  {state}")

    status = {"started_at": time.time(), "args": vars(args), "units": [
        {k: u[k] for k in ("model", "seed", "checkpoint", "expected", "done")} for u in plan
    ]}
    write_status(status)

    # ---- run ------------------------------------------------------------------
    for i, u in enumerate(plan):
        if not u["missing"]:
            continue
        cfg = dataclasses.replace(DEFAULT_CONFIG, model=u["model"],
                                  max_steps=args.steps, seed=u["seed"])
        status["current"] = {"model": u["model"], "seed": u["seed"]}
        write_status(status)
        print(f"\n[{i + 1}/{len(plan)}] {u['model']} seed {u['seed']}: "
              f"{len(u['missing'])} forecasts...")
        try:
            run_forecasts(
                paths[u["seed"]], cfg,
                checkpoint_path=u["checkpoint"], checkpoint_append=True,
                steps=u["missing"], max_workers=args.workers, progress=True,
            )
            status["units"][i]["done"] = status["units"][i]["expected"]
        except Exception as exc:  # noqa: BLE001 — one bad model must not kill the rest
            print(f"  unit failed: {exc}")
            status["units"][i]["error"] = str(exc)[:200]
        write_status(status)

    status["current"] = None
    status["finished_at"] = time.time()
    write_status(status)

    # ---- leaderboard ------------------------------------------------------------
    print("\n" + "=" * 78)
    print("SHOWDOWN LEADERBOARD  (cal err vs p_true; capture = share of readable signal)")
    print("=" * 78)
    rows = []
    for m in models:
        recs = []
        for s in seeds:
            ck = RUNS / f"showdown_{slug(m)}_s{s}.jsonl"
            if ck.exists():
                recs += [r for r in load_checkpoint(str(ck)) if not r.get("error")]
        if not recs:
            continue
        p = np.array([r["model_prob"] for r in recs])
        pt = np.array([r["p_true"] for r in recs])
        bay = np.array([r["baselines"]["bayes_filter"] for r in recs])
        coin = float(np.mean(np.abs(0.5 - pt)))
        ce = float(np.mean(np.abs(p - pt)))
        bce = float(np.mean(np.abs(bay - pt)))
        rows.append({
            "model": m, "n": len(recs), "cal_err": ce,
            "overconf": float(np.mean(np.abs(p - 0.5) > np.abs(pt - 0.5))),
            "capture": (coin - ce) / max(coin - bce, 1e-9),
        })
    rows.sort(key=lambda r: r["cal_err"])
    print(f"{'model':<44}{'n':>6}{'cal_err':>9}{'overconf':>10}{'capture':>9}")
    for r in rows:
        print(f"{r['model']:<44}{r['n']:>6}{r['cal_err']:>9.4f}"
              f"{r['overconf']:>10.0%}{r['capture']:>9.0%}")
    (RUNS / "showdown_summary.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"\nsummary -> {RUNS / 'showdown_summary.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
