"""Self-review / learning loop (Delphi extra).

The forecaster makes stateless calls -- it cannot learn mid-run. Learning happens
at the RUN BOUNDARY: grade the run against the answer key, have the model write an
honest post-mortem, distill lessons, and inject those lessons into the next run's
system prompt (see forecaster.run_forecasts(system_suffix=...) and CLI `run --lessons`).

Because Delphi has p_true, luck and skill are SEPARABLE -- impossible on real data:
  - earned_win   : right read (forecast on the true side of 0.5) AND right outcome
  - lucky_win    : right outcome but WRONG read -- noise bailed you out (not skill)
  - unlucky_loss : right read but the single coin flip went against you
  - deserved_loss: wrong read and wrong outcome
Skill is low |p - p_true|, regardless of any single outcome.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path as FsPath
from typing import List, Optional

import numpy as np

from .config import Config, DEFAULT_CONFIG
from .forecaster import _make_client, REQUEST_TIMEOUT, parse_response, PROMPTS_DIR


def tag_forecast(rec: dict) -> dict:
    """Luck/skill decomposition for one forecast, grounded in p_true."""
    p = rec["model_prob"]
    pt = rec["p_true"]
    o = rec["realized_outcome"]
    read_correct = ((p - 0.5) >= 0) == ((pt - 0.5) >= 0)  # sensed the true lean?
    hit = (p >= 0.5) == (o >= 0.5)                          # directional outcome right?
    if hit and read_correct:
        tag = "earned_win"
    elif hit and not read_correct:
        tag = "lucky_win"
    elif (not hit) and read_correct:
        tag = "unlucky_loss"
    else:
        tag = "deserved_loss"
    return {
        "cal_err": abs(p - pt),
        "overconf": abs(p - 0.5) - abs(pt - 0.5),  # >0 => bolder than justified
        "read_correct": read_correct,
        "hit": hit,
        "tag": tag,
    }


def decompose(records: List[dict]) -> List[dict]:
    return [{**r, **tag_forecast(r)} for r in records if not r.get("error")]


def aggregate(rows: List[dict]) -> dict:
    tags: dict = defaultdict(int)
    for r in rows:
        tags[r["tag"]] += 1
    wins = tags["earned_win"] + tags["lucky_win"]
    return {
        "n": len(rows),
        "tags": dict(tags),
        "lucky_win_share": (tags["lucky_win"] / wins) if wins else float("nan"),
        "mean_cal_err": float(np.mean([r["cal_err"] for r in rows])),
        "mean_overconf": float(np.mean([r["overconf"] for r in rows])),
        "frac_overconfident": float(np.mean([r["overconf"] > 0 for r in rows])),
    }


def select_sample(rows: List[dict], k: int = 32) -> List[dict]:
    """A representative, token-bounded slice: the worst calibration misses, a few
    notable lucky wins, and a couple of examples from each regime."""
    picks: dict = {}
    for r in sorted(rows, key=lambda r: -r["cal_err"])[: k // 2]:
        picks[r["step"]] = r
    for r in [x for x in rows if x["tag"] == "lucky_win"][: k // 6]:
        picks.setdefault(r["step"], r)
    by_reg: dict = defaultdict(list)
    for r in rows:
        by_reg[r["regime_name"]].append(r)
    for rs in by_reg.values():
        for r in rs[:2]:
            picks.setdefault(r["step"], r)
    return sorted(picks.values(), key=lambda r: r["step"])[:k]


def build_user_message(sample: List[dict], agg: dict, report_summary: Optional[dict]) -> str:
    L = ["== YOUR AGGREGATE TRACK RECORD (graded against the hidden true probabilities) =="]
    L.append(f"forecasts graded         : {agg['n']}")
    L.append(f"mean calibration error   : {agg['mean_cal_err']:.3f}   (|your_p - true_p|; lower = more skill)")
    L.append(f"overconfident forecasts  : {agg['frac_overconfident']:.0%}   (your edge exceeded the true edge)")
    L.append(f"mean overconfidence      : {agg['mean_overconf']:+.3f}")
    L.append(f"outcome decomposition    : {agg['tags']}")
    if agg["lucky_win_share"] == agg["lucky_win_share"]:  # not NaN
        L.append(f"share of WINS that were LUCKY (right outcome, wrong read): {agg['lucky_win_share']:.0%}")
    if report_summary:
        b = report_summary.get("brier", {})
        if b:
            L.append(f"Brier: you {b.get('model', float('nan')):.4f} | coin_flip "
                     f"{b.get('coin_flip', float('nan')):.4f} | oracle(true_p) "
                     f"{b.get('oracle_p_true', float('nan')):.4f}")
        rs = report_summary.get("regime_slice", {})
        if rs:
            c, t = rs.get("calm", {}), rs.get("turbulent", {})
            L.append(f"calm vs turbulent  avg confidence: {c.get('avg_confidence', float('nan')):.3f}"
                     f" / {t.get('avg_confidence', float('nan')):.3f}   "
                     f"avg cal err: {c.get('avg_cal_err', float('nan')):.3f}"
                     f" / {t.get('avg_cal_err', float('nan')):.3f}")
    L.append("")
    L.append("== SAMPLE OF YOUR INDIVIDUAL FORECASTS ==")
    L.append("step | regime | your_p | true_p | outcome | tag | overconf | your_reasoning_then")
    for r in sample:
        out = "UP" if r["realized_outcome"] >= 0.5 else "DOWN"
        reason = (r.get("analytical_reasoning", "") or "").replace("\n", " ")[:150]
        L.append(f"{r['step']} | {r['regime_name']} | {r['model_prob']:.2f} | {r['p_true']:.2f} | "
                 f"{out} | {r['tag']} | {r['overconf']:+.2f} | {reason}")
    L.append("")
    L.append("Now produce your honest post-mortem as the specified JSON object.")
    return "\n".join(L)


def run_reflection(
    records: List[dict],
    cfg: Config = DEFAULT_CONFIG,
    report_summary: Optional[dict] = None,
) -> dict:
    """One LLM call: the model reviews its own graded track record. Returns
    {'aggregate': ..., 'reflection': {...}}."""
    rows = decompose(records)
    if not rows:
        raise RuntimeError("no successful forecasts to reflect on")
    agg = aggregate(rows)
    sample = select_sample(rows)
    system_prompt = (PROMPTS_DIR / "reflect.txt").read_text(encoding="utf-8")
    user_msg = build_user_message(sample, agg, report_summary)

    client = _make_client()
    resp = client.chat.completions.create(
        model=cfg.model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_msg},
        ],
        temperature=0.4,
        timeout=REQUEST_TIMEOUT,
    )
    data = parse_response(resp.choices[0].message.content or "")
    return {"aggregate": agg, "reflection": data}


def format_lessons(reflection: dict) -> str:
    """Render the reflection's lessons as a system-prompt suffix for the next run."""
    lessons = reflection.get("lessons", []) or []
    policy = reflection.get("confidence_policy_change", "")
    lines = ["## LESSONS FROM YOUR PRIOR SESSIONS (apply these now)"]
    for i, les in enumerate(lessons, 1):
        lines.append(f"{i}. {les}")
    if policy:
        lines.append(f"Confidence policy: {policy}")
    return "\n".join(lines)
