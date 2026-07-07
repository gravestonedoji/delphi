"""Run lifecycle for the web dashboard: discover runs, read live state,
launch/resume the detached runner, validate model ids, edit the shared
model list.

State logic (RUNNING / STALLED / DEAD / DONE) replicates dashboard.py exactly
(PID liveness + newest file activity); the terminal dashboard and this web view
will always agree.
"""

from __future__ import annotations

import dataclasses
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path as FsPath

from dashboard import STALL_AFTER, count_lines, pid_alive
from selfserve import RUNS
from . import runspec

PROJECT_ROOT = FsPath(__file__).resolve().parent.parent
MODELS_TXT = PROJECT_ROOT / "showdown_models.txt"

# Windows: a detached process survives its parent — killing the server (or the
# whole terminal) leaves the run alive, same independence as the .bat runners.
DETACHED_PROCESS = 0x00000008
CREATE_NEW_PROCESS_GROUP = 0x00000200


# ---------------------------------------------------------------- model list

def read_models() -> dict:
    """Parse showdown_models.txt: active ids in order + the raw text."""
    raw = MODELS_TXT.read_text(encoding="utf-8") if MODELS_TXT.exists() else ""
    models = []
    for line in raw.splitlines():
        stripped = line.split("#", 1)[0].strip()
        if stripped:
            comment = line.split("#", 1)[1].strip() if "#" in line else ""
            models.append({"id": stripped, "comment": comment})
    return {"models": models, "raw": raw}


def write_models(ids: list[str]) -> dict:
    """Rewrite showdown_models.txt to exactly ``ids`` while preserving comment
    and blank lines, and each kept model's inline comment. New ids append at
    the end. The CLI (showdown.bat) reads the same file unchanged."""
    ids = [i.strip() for i in ids if i.strip()]
    if not MODELS_TXT.exists():
        MODELS_TXT.write_text("\n".join(ids) + "\n", encoding="utf-8")
        return read_models()
    keep = set(ids)
    seen = []
    out_lines = []
    for line in MODELS_TXT.read_text(encoding="utf-8").splitlines():
        stripped = line.split("#", 1)[0].strip()
        if not stripped:               # blank or pure comment — preserve
            out_lines.append(line)
        elif stripped in keep:         # kept model — preserve its line verbatim
            out_lines.append(line)
            seen.append(stripped)
        # else: removed model — drop the line
    new = [i for i in ids if i not in seen]
    if new:
        out_lines += new
    MODELS_TXT.write_text("\n".join(out_lines).rstrip("\n") + "\n", encoding="utf-8")
    return read_models()


# ---------------------------------------------------------------- validation

def _validate_one(model_id: str, world: str) -> dict:
    """The --validate check from run_showdown.py: ONE cheap real call."""
    from delphi.generator import generate_path
    from delphi.forecaster import run_forecasts
    base = runspec.base_config(world)
    cfg = dataclasses.replace(base, model=model_id, max_steps=1,
                              path_length=base.window + 80)
    try:
        path = generate_path(cfg)
        fc = run_forecasts(path, cfg, progress=False, max_workers=1)
        bad = [f for f in fc if f.error]
        if bad:
            return {"model": model_id, "ok": False, "error": bad[0].error[:160]}
        return {"model": model_id, "ok": True, "prob": fc[0].model_prob}
    except Exception as exc:  # noqa: BLE001
        return {"model": model_id, "ok": False, "error": str(exc)[:160]}


def validate_models(model_ids: list[str], world: str = "v1") -> list[dict]:
    with ThreadPoolExecutor(max_workers=min(8, max(1, len(model_ids)))) as pool:
        return list(pool.map(lambda m: _validate_one(m, world), model_ids))


# ---------------------------------------------------------------- lifecycle

def spawn_runner(tag: str) -> int:
    """Launch run_web.py detached; returns the new PID. Resuming is the same
    call — the runner skips finished units and tops up partial ones."""
    runspec.WEB.mkdir(parents=True, exist_ok=True)
    log = open(runspec.log_path(tag), "a", encoding="utf-8")
    proc = subprocess.Popen(
        [sys.executable, "-u", str(PROJECT_ROOT / "run_web.py"),
         "--spec", str(runspec.spec_path(tag))],
        cwd=str(PROJECT_ROOT),
        stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
        creationflags=DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP,
    )
    return proc.pid


def _read_json(path: FsPath) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def count_error_lines(path: str) -> int:
    """Failed-call records in a checkpoint, counted without JSON-parsing.
    A record's error field serializes as '"error": null' or '"error": "..."';
    the quoted form cannot appear inside string values (their quotes are
    escaped), so a substring scan is exact and cheap enough to poll."""
    p = FsPath(path)
    if not p.exists():
        return 0
    n = 0
    with open(p, "rb") as fh:
        for line in fh:
            if b'"error": "' in line:
                n += 1
    return n


def run_state(status: dict, status_file: FsPath) -> dict:
    """RUNNING / STALLED / DEAD / DONE + live per-unit progress — the
    dashboard.py logic verbatim."""
    units = [dict(u) for u in status.get("units", [])]
    for u in units:
        u["live_done"] = count_lines(u["checkpoint"])
        u["live_errors"] = count_error_lines(u["checkpoint"])
    total = sum(u["expected"] for u in units)
    done = sum(min(u["live_done"], u["expected"]) for u in units)
    errors = sum(u["live_errors"] for u in units)

    mtimes = [status_file.stat().st_mtime] + [
        FsPath(u["checkpoint"]).stat().st_mtime
        for u in units if FsPath(u["checkpoint"]).exists()
    ]
    idle = time.time() - max(mtimes)
    finished = (total > 0 and done >= total) or status.get("finished_at")
    alive = pid_alive(int(status.get("pid", -1)))

    if status.get("error"):
        state, hint = "DEAD", status["error"]
    elif finished:
        state, hint = "DONE", ""
    elif alive and idle < STALL_AFTER:
        state, hint = "RUNNING", ""
    elif alive:
        state, hint = "STALLED", f"no file activity for {int(idle)}s (long call/retry, or wedged)"
    else:
        state, hint = "DEAD", "process gone — resume to continue (nothing lost)"
    return {"state": state, "hint": hint, "done": done, "total": total,
            "errors": errors, "idle_seconds": int(idle), "units": units,
            "alive": alive}


def discover_runs() -> list[dict]:
    """Every run with a runs/*_status.json — web-launched AND legacy
    (showdown / haiku_stack / dial / anchor), newest first."""
    out = []
    for f in RUNS.glob("*_status.json"):
        tag = f.name[: -len("_status.json")]
        status = _read_json(f)
        if not status or "units" not in status:
            continue
        st = run_state(status, f)
        spec = status.get("spec") or _read_json(runspec.spec_path(tag))
        out.append({
            "tag": tag,
            "name": status.get("name") or (spec or {}).get("name") or tag,
            "web": runspec.spec_path(tag).exists(),
            "world": (spec or {}).get("world", "v1"),
            "state": st["state"],
            "hint": st["hint"],
            "done": st["done"],
            "total": st["total"],
            "errors": st["errors"],
            "n_units": len(status.get("units", [])),
            "started_at": status.get("started_at"),
            "finished_at": status.get("finished_at"),
            "updated_at": status.get("updated_at"),
            "gate": status.get("gate"),
            "has_summary": runspec.summary_path(tag).exists(),
        })
    out.sort(key=lambda r: r.get("started_at") or 0, reverse=True)
    return out


def run_detail(tag: str) -> dict:
    """Monitor payload for one run: state, per-unit live bars, current unit."""
    f = runspec.status_path(tag)
    status = _read_json(f)
    if not status:
        raise KeyError(f"no status file for run {tag!r}")
    st = run_state(status, f)
    spec = status.get("spec") or _read_json(runspec.spec_path(tag))
    return {
        "tag": tag,
        "name": status.get("name") or (spec or {}).get("name") or tag,
        "web": runspec.spec_path(tag).exists(),
        "world": (spec or {}).get("world", "v1"),
        "spec": spec,
        "gate": status.get("gate"),
        "error": status.get("error"),
        "current": status.get("current"),
        "started_at": status.get("started_at"),
        "finished_at": status.get("finished_at"),
        "updated_at": status.get("updated_at"),
        **st,
    }


def launch(spec: dict) -> dict:
    """Validate, persist the spec, spawn the detached runner."""
    problems = runspec.validate_spec(spec)
    if problems:
        raise ValueError("; ".join(problems))
    runspec.save_spec(spec)
    pid = spawn_runner(spec["tag"])
    return {"tag": spec["tag"], "pid": pid}


def resume(tag: str) -> dict:
    """Relaunch a web run with the SAME spec — skips finished, tops up partial."""
    if not runspec.spec_path(tag).exists():
        raise KeyError(f"run {tag!r} has no spec (legacy runs resume via their .bat)")
    status = _read_json(runspec.status_path(tag))
    if status and pid_alive(int(status.get("pid", -1))) and not status.get("finished_at"):
        return {"tag": tag, "pid": status["pid"], "already_running": True}
    pid = spawn_runner(tag)
    return {"tag": tag, "pid": pid, "already_running": False}


def retry_failed(tag: str) -> dict:
    """Drop the error-fallback records from a web run's checkpoints, then
    relaunch it: the runner sees those steps as missing and RETRIES them.
    Successful forecasts are never touched, so no paid call is repeated."""
    from delphi.forecaster import load_checkpoint
    if not runspec.spec_path(tag).exists():
        raise KeyError(f"run {tag!r} has no spec (web runs only)")
    status = _read_json(runspec.status_path(tag))
    if not status:
        raise KeyError(f"no status file for run {tag!r}")
    if pid_alive(int(status.get("pid", -1))) and not status.get("finished_at"):
        raise ValueError("run is still active — wait for it to finish or die first")

    cleared = 0
    for u in status.get("units", []):
        ck = FsPath(u["checkpoint"])
        if not ck.exists():
            continue
        recs = load_checkpoint(str(ck))
        kept = [r for r in recs if not r.get("error")]
        if len(kept) == len(recs):
            continue
        cleared += len(recs) - len(kept)
        tmp = ck.with_suffix(".jsonl.tmp")
        with open(tmp, "w", encoding="utf-8") as fh:
            for r in kept:
                fh.write(json.dumps(r) + "\n")
        tmp.replace(ck)
    if cleared == 0:
        return {"tag": tag, "cleared": 0, "pid": None}
    pid = spawn_runner(tag)
    return {"tag": tag, "cleared": cleared, "pid": pid}
