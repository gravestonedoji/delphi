"""Web-composed run — self-serve, resumable, Claude-independent.

The web dashboard (webapp/server.py) writes a spec to runs/web/<tag>_spec.json
and spawns this script DETACHED, so closing the browser or killing the server
changes nothing. It is also a plain CLI:

    python run_web.py --spec runs/web/<tag>_spec.json     # run / RESUME

Contract (identical to run_showdown.py / selfserve.py, summary.md §11):
  - THE GATE: the answer-key self-test runs first, on the spec's world, on
    EVERY launch (3s, offline). No LLM is called unless it passes.
  - every forecast checkpoints to its unit .jsonl immediately;
  - rerunning the same spec SKIPS finished units and TOPS UP partial ones;
  - status -> runs/<tag>_status.json (dashboard.py format; the terminal
    dashboard works on web runs too: dashboard.bat --status runs\\<tag>_status.json);
  - verdict -> runs/<tag>_summary.json.

A unit is (model x preprompt x seed); ALL arms run identical seeds and
identical step lists (paired fairness).
"""
from __future__ import annotations

import argparse
import json
import sys
import time

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

from delphi.forecaster import load_checkpoint, run_forecasts
from selfserve import RUNS, HEADER, fmt_row, good, metrics, write_status
from webapp import runspec


def run_gate(spec: dict, status: dict, status_file) -> bool:
    """The answer-key self-test gate — must pass before any LLM call."""
    from tests.test_answer_key import run as gate
    t0 = time.time()
    ok = gate(runspec.base_config(spec["world"]))
    status["gate"] = {"world": spec["world"], "passed": bool(ok),
                      "seconds": round(time.time() - t0, 1)}
    write_status(status_file, status)
    return ok


def main() -> int:
    ap = argparse.ArgumentParser(description="Web-composed run (resumable)")
    ap.add_argument("--spec", required=True, help="runs/web/<tag>_spec.json")
    args = ap.parse_args()

    spec = runspec.load_spec(args.spec)
    tag = spec["tag"]
    RUNS.mkdir(exist_ok=True)
    status_file = runspec.status_path(tag)

    status = {"started_at": time.time(), "tag": tag, "name": spec.get("name", tag),
              "spec": {k: v for k, v in spec.items() if k != "created_at"},
              "units": []}
    write_status(status_file, status)

    # ---- THE GATE (offline, ~3s) — hard rule: no LLM call without it --------
    if not run_gate(spec, status, status_file):
        status["finished_at"] = time.time()
        status["error"] = "answer-key gate FAILED — run aborted before any LLM call"
        write_status(status_file, status)
        print(status["error"])
        return 1

    # ---- plan (with resume detection) ---------------------------------------
    paths = runspec.generate_paths(spec)
    expected = runspec.expected_steps(spec, paths)
    plan = runspec.build_plan(spec, expected)

    total = sum(u["expected"] for u in plan)
    already = sum(u["done"] for u in plan)
    print(f"plan: {len(spec['models'])} models x {len(spec['preprompts'])} preprompts "
          f"x {len(spec['seeds'])} seeds = {len(plan)} units, {total} forecasts "
          f"({already} already done, {total - already} to go)")
    for u in plan:
        state = "DONE" if not u["missing"] else f"{u['done']}/{u['expected']}"
        print(f"  {u['model']:<52} seed {u['seed']}  {state}")

    status["units"] = [
        {k: u[k] for k in ("model", "model_id", "preprompt", "seed",
                           "checkpoint", "expected", "done")}
        for u in plan
    ]
    write_status(status_file, status)

    # ---- run -----------------------------------------------------------------
    workers = int(spec.get("workers", 8))
    for i, u in enumerate(plan):
        if not u["missing"]:
            continue
        cfg = runspec.spec_config(spec, u["model_id"], u["preprompt"], u["seed"])
        status["current"] = {"model": u["model"], "seed": u["seed"]}
        write_status(status_file, status)
        print(f"\n[{i + 1}/{len(plan)}] {u['model']} seed {u['seed']}: "
              f"{len(u['missing'])} forecasts...")
        try:
            run_forecasts(
                paths[u["seed"]], cfg,
                checkpoint_path=u["checkpoint"], checkpoint_append=True,
                steps=u["missing"], max_workers=workers, progress=True,
            )
            status["units"][i]["done"] = status["units"][i]["expected"]
        except Exception as exc:  # noqa: BLE001 — one bad unit must not kill the rest
            print(f"  unit failed: {exc}")
            status["units"][i]["error"] = str(exc)[:200]
        write_status(status_file, status)

    status["current"] = None
    status["finished_at"] = time.time()
    write_status(status_file, status)

    # ---- summary (per-arm pooled + per-seed, raw answer-key metrics) ---------
    arms: dict[str, dict] = {}
    per_seed: dict[str, dict] = {}
    for m in spec["models"]:
        for p in spec["preprompts"]:
            label = runspec.arm_label(m, p)
            pooled = []
            for s in spec["seeds"]:
                ck = runspec.checkpoint_path(tag, m, p, s)
                if not ck.exists():
                    continue
                recs = load_checkpoint(str(ck))
                pooled += recs
                if good(recs):
                    per_seed.setdefault(label, {})[str(s)] = metrics(recs)
            if good(pooled):
                arms[label] = metrics(pooled)

    print("\n" + "=" * 78)
    print(f"RUN {spec.get('name', tag)}  (world {spec['world']}; "
          f"cal err vs p_true; capture = share of readable signal)")
    print("=" * 78)
    print(HEADER)
    for label, m in sorted(arms.items(), key=lambda kv: kv[1]["cal_err"]):
        print(fmt_row(label[:28], m))
    if arms:
        anym = next(iter(arms.values()))
        print(fmt_row("(coin)", {"n": anym["n"], "cal_err": anym["coin_err"],
                                 "overconf": 0.0, "capture": 0.0}))
        print(fmt_row("(Bayes ceiling)", {"n": anym["n"], "cal_err": anym["bayes_err"],
                                          "overconf": 0.0, "capture": 1.0}))

    out = {"tag": tag, "name": spec.get("name", tag), "world": spec["world"],
           "spec": spec, "arms": arms, "per_seed": per_seed,
           "finished_at": time.time()}
    runspec.summary_path(tag).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nsummary -> {runspec.summary_path(tag)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
