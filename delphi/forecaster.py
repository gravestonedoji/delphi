"""Component 3 + 4 — the forecaster and the model wiring (spec sections 5, 6).

The LLM sees ONLY the tape so far: a rolling window of the most recent bars
(``cfg.window``) plus "the current session is Step {t}". It is never told the
regimes, the matrix, or that jumps exist. It must infer the character of the
world from the numbers alone.

All LLM calls go through OpenRouter via an OpenAI-compatible client. The model
is a config field, so the same harness can be pointed at any model by changing
one string. Forecasts run concurrently (thread pool) for speed.
"""

from __future__ import annotations

import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from pathlib import Path as FsPath
from typing import List, Optional

import numpy as np
from dotenv import load_dotenv
from openai import OpenAI

from .baselines import all_baselines
from .config import Config, DEFAULT_CONFIG
from .features import compute_features, render_features
from .generator import Bar, Path
from .scoring import compute_outcome

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
PROMPTS_DIR = FsPath(__file__).resolve().parent.parent / "prompts"

# Defensive confidence clamp (the prompt already forbids 0.00 / 1.00).
PROB_FLOOR = 0.01
PROB_CEIL = 0.99

# Per-call robustness: a single stalled socket must not hang the whole run.
REQUEST_TIMEOUT = 60.0   # seconds per LLM call
MAX_ATTEMPTS = 3         # retries on timeout/transient error before falling back


@dataclass
class Forecast:
    step: int                 # anchor step t
    target_step: int          # t + 1
    model_prob: float         # clamped forecast_probability
    directional_claim: str
    analytical_reasoning: str
    # ground truth (NEVER shown to the model), stored alongside for grading:
    regime_index: int
    regime_name: str
    p_true: float             # P(close[t+1] >= close[t] | regime at t)
    realized_outcome: float   # 1.0 if next bar up/flat else 0.0
    next_jumped: bool         # did a jump fire on step t+1 (couldn't be known)
    baselines: dict           # point-in-time baseline probabilities
    error: Optional[str] = None  # set if the call/parse failed (model_prob=0.50)
    regime_claim: str = ""    # model's stated tape-character label (5 generic labels)
    weeks_since_change: int = -1  # ground truth: bars since the regime last flipped


def load_system_prompt(cfg: Config = DEFAULT_CONFIG) -> str:
    """Load the system prompt selected by ``cfg.prompt_mode`` from ``prompts/``."""
    path = PROMPTS_DIR / f"{cfg.prompt_mode}.txt"
    return path.read_text(encoding="utf-8")


def _make_client() -> OpenAI:
    load_dotenv()
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY not set (put it in .env)")
    # timeout caps each request; max_retries=0 because we run our own retry loop
    return OpenAI(
        base_url=OPENROUTER_BASE_URL,
        api_key=api_key,
        timeout=REQUEST_TIMEOUT,
        max_retries=0,
    )


def render_window(bars: List[Bar], t: int, cfg: Config, with_features: bool = True,
                  extra_block: str = "") -> str:
    """Build the blind user message: the windowed tape + computed indicators +
    the current step.

    Only public columns are rendered — never regime, p_true, or jump flags. The
    indicators are pure arithmetic over the same public window (features.py), so
    they add zero information; they only spare the model unreliable mental math.
    """
    start = max(0, t - cfg.window + 1)
    window = bars[start : t + 1]
    lines = ["Step,Open,High,Low,Close,Volume"]
    for b in window:
        lines.append(f"{b.step},{b.open},{b.high},{b.low},{b.close},{b.volume}")
    table = "\n".join(lines)
    feat_block = ""
    if with_features:
        closes = np.array([b.close for b in bars])
        volumes = np.array([b.volume for b in bars])
        feat_block = render_features(compute_features(closes, volumes, t, start)) + "\n\n"
    if extra_block:
        feat_block += extra_block.rstrip() + "\n\n"
    return (
        "Recent price history (most recent row is the current session):\n\n"
        f"{table}\n\n"
        f"{feat_block}"
        f"The current session is Step {t}. Estimate the probability that "
        f"Close[{t + 1}] >= Close[{t}]. Return ONLY the JSON object."
    )


def parse_response(content: str) -> dict:
    """Parse the model's JSON. Fall back to the first {...} block if the model
    wrapped it in stray text. Raises ValueError if nothing parseable is found.
    """
    content = content.strip()
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{.*\}", content, re.DOTALL)
    if match:
        return json.loads(match.group(0))
    raise ValueError("no JSON object found in model response")


def _clamp(p: float) -> float:
    return max(PROB_FLOOR, min(PROB_CEIL, float(p)))


def _forecast_one(
    client: OpenAI,
    system_prompt: str,
    bars: List[Bar],
    log_returns: np.ndarray,
    t: int,
    cfg: Config,
    extra_baselines: Optional[dict] = None,
    user_extra: str = "",
) -> Forecast:
    anchor = bars[t]
    nxt = bars[t + 1]
    realized = compute_outcome(anchor.close, nxt.close, cfg.tie_rule)
    # baselines use only returns up to and including step t (point-in-time)
    baselines = all_baselines(log_returns[: t + 1], cfg)
    if extra_baselines:
        baselines.update(extra_baselines)

    # ground truth for the detection-lag diagnostic (stored, never shown)
    j = t
    while j > 0 and bars[j - 1].regime_index == anchor.regime_index:
        j -= 1
    weeks_since_change = t - j + 1

    user_msg = render_window(bars, t, cfg, extra_block=user_extra)
    # OpenRouter reasoning dial: same weights, different thinking budget.
    extra_kwargs = (
        {"extra_body": {"reasoning": {"effort": cfg.reasoning_effort}}}
        if cfg.reasoning_effort else {}
    )
    common = dict(
        regime_index=anchor.regime_index,
        regime_name=anchor.regime_name,
        p_true=anchor.p_true_next,
        realized_outcome=realized,
        next_jumped=nxt.jumped,
        baselines=baselines,
        step=t,
        target_step=t + 1,
        weeks_since_change=weeks_since_change,
    )

    last_exc: Optional[Exception] = None
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            resp = client.chat.completions.create(
                model=cfg.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_msg},
                ],
                temperature=0.3,
                timeout=REQUEST_TIMEOUT,
                **extra_kwargs,
            )
            content = resp.choices[0].message.content or ""
            data = parse_response(content)
            prob = _clamp(data["forecast_probability"])
            return Forecast(
                model_prob=prob,
                directional_claim=str(data.get("directional_claim", f"Close[{t+1}] >= Close[{t}]")),
                analytical_reasoning=str(data.get("analytical_reasoning", "")),
                regime_claim=str(data.get("regime_claim", "")).strip().lower(),
                **common,
            )
        except Exception as exc:  # noqa: BLE001 - retry, then fall back
            last_exc = exc
            if attempt < MAX_ATTEMPTS:
                time.sleep(1.5 * attempt)  # brief backoff before retry

    # all attempts failed -> record fallback, keep the run going
    return Forecast(
        model_prob=0.50,
        directional_claim=f"Close[{t+1}] >= Close[{t}]",
        analytical_reasoning="",
        error=f"{type(last_exc).__name__}: {last_exc}",
        **common,
    )


def select_steps(cfg: Config) -> List[int]:
    """Choose which anchor steps to forecast. Valid range is
    [window-1, path_length-2] (need a full-ish window behind and a next bar
    ahead). Evenly spaced across the path so calm AND turbulent stretches are
    both sampled, capped at ``max_steps`` LLM calls.
    """
    lo = cfg.window - 1
    hi = cfg.path_length - 2
    if hi < lo:
        return []
    available = hi - lo + 1
    n = min(cfg.max_steps, available)
    # evenly spaced, unique, sorted
    idx = np.unique(np.linspace(lo, hi, n).round().astype(int))
    return idx.tolist()


def select_steps_stratified(path: Path, cfg: Config, turbulent_frac: float = 0.35) -> List[int]:
    """Like ``select_steps`` but OVERSAMPLES turbulent regimes so a small run still
    has enough turbulent forecasts to slice on. Turbulent regimes are ~11% of the
    world; at n=50 the natural draw gives ~5 turbulent steps (useless), so we aim
    for ``turbulent_frac`` of the budget from turbulent steps. Even spacing within
    each stratum keeps coverage. The aggregate metrics are then over a
    turbulent-ENRICHED sample (consistent across cycles, so still comparable)."""
    lo, hi = cfg.window - 1, cfg.path_length - 2
    if hi < lo:
        return []
    n = min(cfg.max_steps, hi - lo + 1)
    turb = {i for i, r in enumerate(cfg.regimes) if getattr(r, "turbulent", False)}
    cand = range(lo, hi + 1)
    turb_steps = [t for t in cand if path.bars[t].regime_index in turb]
    calm_steps = [t for t in cand if path.bars[t].regime_index not in turb]

    n_turb = min(len(turb_steps), int(round(n * turbulent_frac)))
    n_calm = min(len(calm_steps), n - n_turb)
    n_turb = min(len(turb_steps), n - n_calm)  # backfill turbulent if calm is short

    def even(lst: List[int], k: int) -> List[int]:
        if k <= 0 or not lst:
            return []
        idx = np.unique(np.linspace(0, len(lst) - 1, k).round().astype(int))
        return [lst[i] for i in idx]

    return sorted(set(even(turb_steps, n_turb) + even(calm_steps, n_calm)))


def run_forecasts(
    path: Path,
    cfg: Config = DEFAULT_CONFIG,
    *,
    max_workers: int = 8,
    progress: bool = True,
    checkpoint_path: Optional[str] = None,
    system_suffix: str = "",
    stratify: bool = False,
    steps: Optional[List[int]] = None,
    checkpoint_append: bool = False,
    user_extra_fn=None,
    extra_per_step: Optional[dict] = None,
) -> List[Forecast]:
    """Run the forecaster concurrently over the selected steps.

    If ``checkpoint_path`` is given, each completed forecast is appended to that
    file as a JSON line the instant it lands. So if the process is killed or
    credits run out mid-run, every finished forecast is already on disk and can
    be salvaged into a report (see ``load_checkpoint``).

    ``system_suffix`` is appended to the system prompt -- this is how lessons
    distilled from a prior run's self-review are fed forward (the learning loop).

    ``user_extra_fn(t) -> str`` injects a per-step block into the user message
    (e.g. a synthetic consensus price, see delphi/market.py). ``extra_per_step``
    maps step -> dict merged into that forecast's stored baselines, so per-step
    side information is recorded in the checkpoint for grading.
    """
    client = _make_client()
    system_prompt = load_system_prompt(cfg)
    if system_suffix:
        system_prompt = system_prompt + "\n\n" + system_suffix
    bars = path.bars
    log_returns = path.log_returns()
    if steps is None:
        steps = select_steps_stratified(path, cfg) if stratify else select_steps(cfg)
    if not steps:
        raise RuntimeError("no valid steps to forecast (window/path_length mismatch)")

    # Bayes forward filter (delphi/hmm.py): the point-in-time optimal-machine
    # baseline, computed once for the whole path -- free, deterministic.
    from .hmm import OracleFilter
    bayes_p = OracleFilter(cfg).filter_path(log_returns)

    ckpt = None
    if checkpoint_path:
        FsPath(checkpoint_path).parent.mkdir(parents=True, exist_ok=True)
        ckpt = open(checkpoint_path, "a" if checkpoint_append else "w", encoding="utf-8")

    results: List[Forecast] = []
    done = 0
    try:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = {
                pool.submit(_forecast_one, client, system_prompt, bars, log_returns, t, cfg,
                            {"bayes_filter": float(bayes_p[t]),
                             **(extra_per_step.get(t, {}) if extra_per_step else {})},
                            user_extra_fn(t) if user_extra_fn else ""): t
                for t in steps
            }
            for fut in as_completed(futures):
                fc = fut.result()
                results.append(fc)
                if ckpt is not None:
                    ckpt.write(json.dumps(asdict(fc)) + "\n")
                    ckpt.flush()  # persist immediately so a kill loses nothing
                done += 1
                if progress and (done % 10 == 0 or done == len(steps)):
                    print(f"  forecast {done}/{len(steps)}", flush=True)
    finally:
        if ckpt is not None:
            ckpt.close()

    results.sort(key=lambda f: f.step)
    return results


def forecasts_to_records(forecasts: List[Forecast]) -> List[dict]:
    return [asdict(f) for f in forecasts]


def load_checkpoint(checkpoint_path: str) -> List[dict]:
    """Rebuild forecast records from a JSONL checkpoint (salvage path). Skips
    blank/partial trailing lines."""
    records: List[dict] = []
    with open(checkpoint_path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue  # incomplete final line from an abrupt kill
    records.sort(key=lambda r: r["step"])
    return records
