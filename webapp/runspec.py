"""Run-spec contract shared by run_web.py (the runner) and webapp/server.py.

A web run is described by ONE json file, runs/web/<tag>_spec.json. Everything
else follows the existing self-serve contract (summary.md §11):

  - per-unit checkpoints   runs/<tag>_<model-slug>__<prompt-slug>_s<seed>.jsonl
  - live status            runs/<tag>_status.json   (dashboard.py format)
  - final verdict          runs/<tag>_summary.json

A unit is (model x preprompt x seed). The unit's "model" field in the status
file carries the combined arm label "<model id> + <prompt slug>" so the
existing terminal dashboard.py renders web runs unchanged. All arms of a run
share identical seeds AND identical step lists (paired fairness, same as
run_showdown.py).
"""

from __future__ import annotations

import dataclasses
import json
import re
import time
from pathlib import Path as FsPath

from delphi.config import AGING_CONFIG, DEFAULT_CONFIG, Config
from delphi.forecaster import load_checkpoint, select_steps, select_steps_stratified
from delphi.generator import Path, generate_path
from selfserve import RUNS, slug

WEB = RUNS / "web"
PROMPT_LIBRARY = FsPath(__file__).resolve().parent.parent / "prompts" / "library"

WORLDS = {"v1": DEFAULT_CONFIG, "v2": AGING_CONFIG}


def base_config(world: str) -> Config:
    if world not in WORLDS:
        raise ValueError(f"unknown world {world!r} (use 'v1' or 'v2')")
    return WORLDS[world]


def arm_label(model_id: str, prompt_slug: str) -> str:
    return f"{model_id} + {prompt_slug}"


def checkpoint_path(tag: str, model_id: str, prompt_slug: str, seed: int) -> FsPath:
    return RUNS / f"{tag}_{slug(model_id)}__{slug(prompt_slug)}_s{seed}.jsonl"


def spec_path(tag: str) -> FsPath:
    return WEB / f"{tag}_spec.json"


def log_path(tag: str) -> FsPath:
    return WEB / f"{tag}.log"


def status_path(tag: str) -> FsPath:
    return RUNS / f"{tag}_status.json"


def summary_path(tag: str) -> FsPath:
    return RUNS / f"{tag}_summary.json"


def make_tag(name: str) -> str:
    """Filename-safe unique tag from a human run name."""
    base = re.sub(r"[^a-z0-9]+", "-", (name or "run").lower()).strip("-") or "run"
    tag = f"web-{base}"
    n = 2
    while status_path(tag).exists() or spec_path(tag).exists():
        tag = f"web-{base}-{n}"
        n += 1
    return tag


def validate_spec(spec: dict) -> list[str]:
    """Return a list of human-readable problems ([] = launchable)."""
    problems = []
    if spec.get("world") not in WORLDS:
        problems.append(f"world must be one of {sorted(WORLDS)}")
    if not spec.get("models"):
        problems.append("at least one model id is required")
    if not spec.get("preprompts"):
        problems.append("at least one preprompt is required")
    for p in spec.get("preprompts", []):
        if not (PROMPT_LIBRARY / f"{p}.txt").exists():
            problems.append(f"preprompt {p!r} not found in prompts/library/")
    seeds = spec.get("seeds", [])
    if not seeds:
        problems.append("at least one seed is required")
    if len(set(seeds)) != len(seeds):
        problems.append("seeds must be unique")
    if not isinstance(spec.get("steps_per_seed"), int) or spec["steps_per_seed"] < 1:
        problems.append("steps_per_seed must be a positive integer")
    window = spec.get("window", 120)
    path_length = spec.get("path_length", 4000)
    if path_length < window + 2:
        problems.append("path_length must exceed window + 2")
    if spec.get("reasoning_effort", "") not in ("", "none", "low", "medium", "high", "xhigh"):
        problems.append("reasoning_effort must be empty or none/low/medium/high/xhigh")
    return problems


def spec_config(spec: dict, model_id: str = "", prompt_slug: str = "", seed: int = 0) -> Config:
    """The delphi Config for one unit of this spec (or the base when no unit)."""
    base = base_config(spec["world"])
    changes: dict = {
        "max_steps": spec["steps_per_seed"],
        "window": spec.get("window", base.window),
        "path_length": spec.get("path_length", base.path_length),
        "reasoning_effort": spec.get("reasoning_effort", ""),
    }
    if model_id:
        changes["model"] = model_id
    if prompt_slug:
        # load_system_prompt resolves prompts/<prompt_mode>.txt, so a library
        # prompt is selected with prompt_mode="library/<slug>" — zero forecaster
        # changes needed.
        changes["prompt_mode"] = f"library/{prompt_slug}"
    if seed:
        changes["seed"] = seed
    return dataclasses.replace(base, **changes)


def expected_steps(spec: dict, paths: dict[int, Path]) -> dict[int, list[int]]:
    """Identical step list per seed for EVERY arm (paired fairness)."""
    out = {}
    for s in spec["seeds"]:
        cfg = spec_config(spec, seed=s)
        out[s] = (select_steps_stratified(paths[s], cfg) if spec.get("stratify", True)
                  else select_steps(cfg))
    return out


def generate_paths(spec: dict) -> dict[int, Path]:
    """Deterministic worlds: same seed + config always reproduces the same path."""
    return {s: generate_path(spec_config(spec, seed=s)) for s in spec["seeds"]}


def build_plan(spec: dict, expected: dict[int, list[int]]) -> list[dict]:
    """One unit per (seed, model, preprompt) with resume detection — the same
    skip-finished / top-up-partial behavior as selfserve.build_plan, with the
    extra preprompt dimension."""
    plan = []
    for s in spec["seeds"]:
        for m in spec["models"]:
            for p in spec["preprompts"]:
                ck = checkpoint_path(spec["tag"], m, p, s)
                done = {r["step"] for r in load_checkpoint(str(ck))} if ck.exists() else set()
                missing = [t for t in expected[s] if t not in done]
                plan.append({
                    "model": arm_label(m, p),   # dashboard.py renders this field
                    "model_id": m,
                    "preprompt": p,
                    "seed": s,
                    "checkpoint": str(ck),
                    "expected": len(expected[s]),
                    "done": len(expected[s]) - len(missing),
                    "missing": missing,
                })
    return plan


def load_spec(path: str | FsPath) -> dict:
    spec = json.loads(FsPath(path).read_text(encoding="utf-8"))
    problems = validate_spec(spec)
    if problems:
        raise ValueError("invalid run spec: " + "; ".join(problems))
    return spec


def save_spec(spec: dict) -> FsPath:
    WEB.mkdir(parents=True, exist_ok=True)
    spec.setdefault("created_at", time.time())
    out = spec_path(spec["tag"])
    out.write_text(json.dumps(spec, indent=2), encoding="utf-8")
    return out
