"""Per-model pricing + pre-launch cost estimate.

Pricing comes from OpenRouter's public model catalog (no API key needed),
cached to runs/web/pricing.json for 24h so the composer works offline after
one successful fetch. Models missing from the catalog show as "unknown".

The token estimate is honest about being an estimate: input tokens come from
RENDERING a real prompt for the chosen config (system prompt + the actual
windowed tape at a mid-path step, chars/4); output tokens are a stated flat
assumption (reasoning models bill thinking tokens as output, so real cost can
run above the estimate).
"""

from __future__ import annotations

import json
import time
import urllib.request
from functools import lru_cache

from . import runspec

PRICING_CACHE = runspec.WEB / "pricing.json"
CATALOG_URL = "https://openrouter.ai/api/v1/models"
CACHE_TTL = 24 * 3600
OUT_TOKENS_ASSUMED = 1200  # flat output assumption (JSON + reasoning tokens)


def _fetch_catalog() -> dict:
    req = urllib.request.Request(CATALOG_URL, headers={"User-Agent": "delphi-webapp"})
    with urllib.request.urlopen(req, timeout=15) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    models = {}
    for m in data.get("data", []):
        pr = m.get("pricing") or {}
        try:
            models[m["id"]] = {
                "prompt": float(pr.get("prompt", 0)),       # $ per input token
                "completion": float(pr.get("completion", 0)),  # $ per output token
                "name": m.get("name", m["id"]),
            }
        except (TypeError, ValueError):
            continue
    return models


def get_pricing(refresh: bool = False) -> dict:
    """{model_id: {prompt, completion, name}} — cached, stale-tolerant."""
    cached = None
    if PRICING_CACHE.exists():
        try:
            cached = json.loads(PRICING_CACHE.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            cached = None
    fresh_enough = cached and (time.time() - cached.get("fetched_at", 0) < CACHE_TTL)
    if fresh_enough and not refresh:
        return cached["models"]
    try:
        models = _fetch_catalog()
        runspec.WEB.mkdir(parents=True, exist_ok=True)
        PRICING_CACHE.write_text(
            json.dumps({"fetched_at": time.time(), "models": models}), encoding="utf-8")
        return models
    except Exception:  # offline — stale cache beats nothing
        return cached["models"] if cached else {}


@lru_cache(maxsize=16)
def _input_tokens(world: str, window: int, path_length: int, system_chars: int) -> int:
    """Render one REAL user message for this config and count chars/4."""
    from delphi.forecaster import render_window
    import dataclasses
    cfg = dataclasses.replace(runspec.base_config(world), window=window,
                              path_length=path_length)
    from delphi.generator import generate_path
    path = generate_path(dataclasses.replace(cfg, seed=1234))
    t = max(window - 1, path_length // 2)
    user = render_window(path.bars, min(t, path_length - 2), cfg)
    return (system_chars + len(user)) // 4


def estimate(spec: dict) -> dict:
    """Exact call count (the same expected-step logic the runner uses) +
    ballpark $ per model from catalog pricing."""
    paths = runspec.generate_paths(spec)
    expected = runspec.expected_steps(spec, paths)
    calls_per_arm = sum(len(v) for v in expected.values())
    n_arms = len(spec["models"]) * len(spec["preprompts"])
    total_calls = calls_per_arm * n_arms

    # input tokens: real system prompt + a real rendered tape window
    sys_chars = 0
    for slug in spec["preprompts"]:
        f = runspec.PROMPT_LIBRARY / f"{slug}.txt"
        if f.exists():
            sys_chars = max(sys_chars, len(f.read_text(encoding="utf-8")))
    tok_in = _input_tokens(spec["world"], spec.get("window", 120),
                           spec.get("path_length", 4000), sys_chars)

    pricing = get_pricing()
    per_model, total_usd, unknown = [], 0.0, []
    for m in spec["models"]:
        calls = calls_per_arm * len(spec["preprompts"])
        p = pricing.get(m)
        if p:
            usd = calls * (tok_in * p["prompt"] + OUT_TOKENS_ASSUMED * p["completion"])
            total_usd += usd
        else:
            usd = None
            unknown.append(m)
        per_model.append({"model": m, "calls": calls, "usd": usd,
                          "prompt_per_m": p["prompt"] * 1e6 if p else None,
                          "completion_per_m": p["completion"] * 1e6 if p else None})
    return {
        "total_calls": total_calls,
        "calls_per_arm": calls_per_arm,
        "n_arms": n_arms,
        "tokens_in_per_call": tok_in,
        "tokens_out_assumed": OUT_TOKENS_ASSUMED,
        "per_model": per_model,
        "total_usd_known": total_usd,   # sum over models with known pricing
        "unknown_pricing": unknown,
        "note": ("Estimate: input tokens measured from a real rendered prompt; "
                 f"output assumed {OUT_TOKENS_ASSUMED} tokens/call (reasoning "
                 "models bill thinking as output, so treat $ as a ballpark)."),
    }
