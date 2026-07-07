"""Delphi CLI — generate / selftest / run / report.

  python -m delphi.cli selftest                 # the answer-key gate (offline)
  python -m delphi.cli generate --out runs/path.csv
  python -m delphi.cli run --out runs/forecasts.json [--max-steps N] [--model ID]
  python -m delphi.cli report --forecasts runs/forecasts.json

``run`` generates the seeded path internally, forecasts the capped steps via
OpenRouter, saves the records, and prints the report.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path as FsPath

from .config import DEFAULT_CONFIG, Config
from .generator import generate_path


def _cfg_from_args(args) -> Config:
    """Apply CLI overrides onto DEFAULT_CONFIG without mutating the frozen base."""
    changes = {}
    for fld in ("max_steps", "model", "path_length", "seed", "window"):
        val = getattr(args, fld, None)
        if val is not None:
            changes[fld] = val
    return dataclasses.replace(DEFAULT_CONFIG, **changes) if changes else DEFAULT_CONFIG


def cmd_selftest(args) -> int:
    from tests.test_answer_key import run as run_selftest
    return 0 if run_selftest(_cfg_from_args(args)) else 1


def cmd_generate(args) -> int:
    cfg = _cfg_from_args(args)
    path = generate_path(cfg)
    out = FsPath(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    # public CSV: only the columns the forecaster would ever see
    lines = ["Step,Open,High,Low,Close,Volume"]
    for b in path.bars:
        lines.append(f"{b.step},{b.open},{b.high},{b.low},{b.close},{b.volume}")
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {len(path.bars)} bars -> {out}")
    return 0


def cmd_run(args) -> int:
    cfg = _cfg_from_args(args)
    from .forecaster import run_forecasts, forecasts_to_records
    from .report import build_report

    print(f"generating path (length={cfg.path_length}, seed={cfg.seed}) ...")
    path = generate_path(cfg)

    system_suffix = ""
    if getattr(args, "lessons", None):
        system_suffix = FsPath(args.lessons).read_text(encoding="utf-8")
        print(f"injecting prior lessons from {args.lessons} (learning loop)")

    print(f"forecasting via {cfg.model} (max_steps={cfg.max_steps}) ...")
    out = FsPath(args.out)
    checkpoint = str(out.with_suffix(".jsonl"))
    print(f"checkpoint (live) -> {checkpoint}")
    forecasts = run_forecasts(path, cfg, checkpoint_path=checkpoint, system_suffix=system_suffix)
    records = forecasts_to_records(forecasts)

    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "config": dataclasses.asdict(cfg),
        "records": records,
    }
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"wrote {len(records)} forecasts -> {out}\n")

    report = build_report(records, cfg)
    print(report.text)

    if getattr(args, "reflect", False):
        print("\nrequesting self-review ...")
        _do_reflect(records, cfg, report.summary, lessons_out=args.lessons_out)
    return 0


def _do_reflect(records, cfg, report_summary, lessons_out="runs/lessons.txt"):
    from .reflect import run_reflection, format_lessons
    res = run_reflection(records, cfg, report_summary)
    agg, refl = res["aggregate"], res["reflection"]
    print("\n" + "=" * 72)
    print("MODEL SELF-REVIEW  (luck vs. skill, graded against the answer key)")
    print("=" * 72)
    print(f"outcome decomposition : {agg['tags']}")
    if agg["lucky_win_share"] == agg["lucky_win_share"]:
        print(f"share of wins that were LUCK : {agg['lucky_win_share']:.0%}")
    print(f"mean calibration error: {agg['mean_cal_err']:.3f} | overconfident: {agg['frac_overconfident']:.0%}")
    print("-" * 72)
    print(f"overall: {refl.get('overall_assessment','')}")
    print(f"luck vs skill: {refl.get('luck_vs_skill','')}")
    print(f"what fooled me: {refl.get('what_fooled_me','')}")
    print("biggest mistakes:")
    for m in refl.get("biggest_mistakes", []):
        print(f"  - {m}")
    print("lessons for next run:")
    for les in refl.get("lessons", []):
        print(f"  - {les}")
    print(f"confidence policy change: {refl.get('confidence_policy_change','')}")
    print("=" * 72)
    out = FsPath(lessons_out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(format_lessons(refl), encoding="utf-8")
    print(f"\nlessons saved -> {lessons_out}  (feed into the next run with `run --lessons {lessons_out}`)")


def cmd_reflect(args) -> int:
    from .report import build_report
    payload = json.loads(FsPath(args.forecasts).read_text(encoding="utf-8"))
    records = payload["records"] if isinstance(payload, dict) else payload
    cfg = _cfg_from_args(args)
    summary = build_report(records, cfg).summary
    _do_reflect(records, cfg, summary, lessons_out=args.lessons_out)
    return 0


def cmd_viz(args) -> int:
    cfg = _cfg_from_args(args)
    from .viz import plot_path, load_forecast_records
    path = generate_path(cfg)
    records = load_forecast_records(args.forecasts) if args.forecasts else None
    out = plot_path(
        path, cfg, out=args.out,
        start=args.start, length=args.length,
        forecast_records=records,
    )
    print(f"wrote visualization -> {out}")
    return 0


def cmd_salvage(args) -> int:
    """Build a report from a live checkpoint (.jsonl) after an aborted run."""
    from .forecaster import load_checkpoint
    from .report import build_report
    records = load_checkpoint(args.checkpoint)
    if not records:
        print(f"no records found in {args.checkpoint}")
        return 1
    cfg = _cfg_from_args(args)
    ok = [r for r in records if not r.get("error")]
    print(f"salvaged {len(records)} records ({len(ok)} successful, "
          f"{len(records) - len(ok)} fallbacks) from {args.checkpoint}\n")
    grade = ok if (args.successful_only and ok) else records
    report = build_report(grade, cfg)
    print(report.text)
    return 0


def cmd_report(args) -> int:
    from .report import build_report
    payload = json.loads(FsPath(args.forecasts).read_text(encoding="utf-8"))
    records = payload["records"]
    cfg = _cfg_from_args(args)
    report = build_report(records, cfg)
    print(report.text)
    if args.json:
        FsPath(args.json).write_text(json.dumps(report.summary, indent=2), encoding="utf-8")
        print(f"\nsummary json -> {args.json}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="delphi", description="Synthetic calibration harness")
    sub = p.add_subparsers(dest="cmd", required=True)

    def add_common(sp):
        sp.add_argument("--model", default=None, help="OpenRouter model id override")
        sp.add_argument("--max-steps", dest="max_steps", type=int, default=None)
        sp.add_argument("--path-length", dest="path_length", type=int, default=None)
        sp.add_argument("--window", type=int, default=None)
        sp.add_argument("--seed", type=int, default=None)

    sp = sub.add_parser("selftest", help="run the answer-key gate (offline)")
    add_common(sp)
    sp.set_defaults(func=cmd_selftest)

    sp = sub.add_parser("generate", help="generate a path, write public OHLCV csv")
    add_common(sp)
    sp.add_argument("--out", default="runs/path.csv")
    sp.set_defaults(func=cmd_generate)

    sp = sub.add_parser("run", help="generate + forecast + report")
    add_common(sp)
    sp.add_argument("--out", default="runs/forecasts.json")
    sp.add_argument("--lessons", default=None,
                    help="inject lessons from a prior self-review into the prompt (learning loop)")
    sp.add_argument("--reflect", action="store_true",
                    help="after the run, have the model self-review and write lessons")
    sp.add_argument("--lessons-out", default="runs/lessons.txt",
                    help="where to save distilled lessons (with --reflect)")
    sp.set_defaults(func=cmd_run)

    sp = sub.add_parser("reflect", help="self-review a saved forecasts.json (luck vs skill + lessons)")
    add_common(sp)
    sp.add_argument("--forecasts", required=True)
    sp.add_argument("--lessons-out", default="runs/lessons.txt")
    sp.set_defaults(func=cmd_reflect)

    sp = sub.add_parser("viz", help="render the hidden world (price+regimes+p_true) to a PNG")
    add_common(sp)
    sp.add_argument("--out", default="runs/world.png")
    sp.add_argument("--start", type=int, default=0)
    sp.add_argument("--length", type=int, default=None, help="number of bars to draw")
    sp.add_argument("--forecasts", default=None, help="overlay model vs truth from a forecasts.json")
    sp.set_defaults(func=cmd_viz)

    sp = sub.add_parser("salvage", help="report from a live .jsonl checkpoint (aborted run)")
    add_common(sp)
    sp.add_argument("--checkpoint", required=True, help="path to the .jsonl checkpoint")
    sp.add_argument("--successful-only", action="store_true",
                    help="grade only non-fallback forecasts")
    sp.set_defaults(func=cmd_salvage)

    sp = sub.add_parser("report", help="report from a saved forecasts.json")
    add_common(sp)
    sp.add_argument("--forecasts", required=True)
    sp.add_argument("--json", default=None, help="also write summary json here")
    sp.set_defaults(func=cmd_report)

    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
