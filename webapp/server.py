"""The Delphi web dashboard server — a visual layer over the self-serve
machinery. Start it yourself (delphi_web.bat or):

    python -m uvicorn webapp.server:app --host 127.0.0.1 --port 8400

The server only composes specs, spawns the DETACHED runner (run_web.py), reads
status/checkpoint files, and computes result views. Killing it never kills a
run; closing the browser changes nothing. The CLI runners, dashboard.py, and
the .bat files keep working unchanged alongside it.
"""

from __future__ import annotations

import time
from contextlib import asynccontextmanager
from pathlib import Path as FsPath

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import explainers, preprompts, pricing, results, runspec, runsvc


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    preprompts.bootstrap()
    results.warm_fitted_async("v1")  # so the first Results view is instant
    yield


app = FastAPI(title="Delphi dashboard", docs_url=None, redoc_url=None,
              lifespan=_lifespan)

DIST = FsPath(__file__).resolve().parent / "web" / "dist"


# ----------------------------------------------------------------- requests

class ModelsBody(BaseModel):
    models: list[str]


class ValidateBody(BaseModel):
    models: list[str]
    world: str = "v1"


class PromptCreate(BaseModel):
    name: str
    text: str
    notes: str = ""


class PromptUpdate(BaseModel):
    name: str | None = None
    text: str | None = None
    notes: str | None = None


class RunSpecBody(BaseModel):
    name: str = ""
    world: str = "v1"
    models: list[str]
    preprompts: list[str]
    seeds: list[int]
    steps_per_seed: int = 100
    stratify: bool = True
    window: int = 120
    path_length: int = 4000
    workers: int = 8
    reasoning_effort: str = ""


class CompareBody(BaseModel):
    arms: list[dict] = Field(..., description="[{tag, label}, ...]")


def _spec_dict(body: RunSpecBody) -> dict:
    return body.model_dump()


# ----------------------------------------------------------------- models

@app.get("/api/models")
def get_models():
    return runsvc.read_models()


@app.put("/api/models")
def put_models(body: ModelsBody):
    return runsvc.write_models(body.models)


@app.post("/api/models/validate")
def post_validate(body: ValidateBody):
    if not body.models:
        raise HTTPException(400, "no models given")
    return {"results": runsvc.validate_models(body.models, body.world)}


# ----------------------------------------------------------------- prompts

@app.get("/api/preprompts")
def get_preprompts():
    return {"prompts": preprompts.list_prompts()}


@app.post("/api/preprompts")
def post_preprompt(body: PromptCreate):
    try:
        return preprompts.create_prompt(body.name, body.text, body.notes)
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.put("/api/preprompts/{slug}")
def put_preprompt(slug: str, body: PromptUpdate):
    try:
        return preprompts.update_prompt(slug, body.name, body.text, body.notes)
    except KeyError as e:
        raise HTTPException(404, str(e))
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.delete("/api/preprompts/{slug}")
def delete_preprompt(slug: str):
    try:
        preprompts.delete_prompt(slug)
        return {"ok": True}
    except KeyError as e:
        raise HTTPException(404, str(e))
    except ValueError as e:
        raise HTTPException(400, str(e))


# ----------------------------------------------------------------- pricing

@app.get("/api/pricing")
def get_pricing(refresh: bool = False):
    return {"models": pricing.get_pricing(refresh=refresh)}


@app.post("/api/estimate")
def post_estimate(body: RunSpecBody):
    spec = _spec_dict(body)
    spec["tag"] = "estimate"  # not persisted
    problems = [p for p in runspec.validate_spec(spec)]
    if problems:
        return {"valid": False, "problems": problems}
    try:
        est = pricing.estimate(spec)
    except Exception as e:  # estimate must never block composing
        return {"valid": True, "problems": [], "error": str(e)[:200]}
    return {"valid": True, "problems": [], **est}


# ----------------------------------------------------------------- runs

@app.get("/api/runs")
def get_runs():
    return {"runs": runsvc.discover_runs()}


@app.post("/api/runs")
def post_run(body: RunSpecBody):
    spec = _spec_dict(body)
    spec["name"] = spec["name"].strip() or f"run {time.strftime('%Y-%m-%d %H:%M')}"
    spec["tag"] = runspec.make_tag(spec["name"])
    try:
        return runsvc.launch(spec)
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.get("/api/runs/{tag}")
def get_run(tag: str):
    try:
        return runsvc.run_detail(tag)
    except KeyError as e:
        raise HTTPException(404, str(e))


@app.post("/api/runs/{tag}/resume")
def post_resume(tag: str):
    try:
        return runsvc.resume(tag)
    except KeyError as e:
        raise HTTPException(404, str(e))


@app.post("/api/runs/{tag}/retry_failed")
def post_retry_failed(tag: str):
    try:
        return runsvc.retry_failed(tag)
    except KeyError as e:
        raise HTTPException(404, str(e))
    except ValueError as e:
        raise HTTPException(409, str(e))


@app.get("/api/runs/{tag}/log")
def get_run_log(tag: str, tail: int = 100):
    f = runspec.log_path(tag)
    if not f.exists():
        return {"log": ""}
    lines = f.read_text(encoding="utf-8", errors="replace").splitlines()
    return {"log": "\n".join(lines[-tail:])}


# ----------------------------------------------------------------- results

@app.get("/api/runs/{tag}/results")
def get_results(tag: str):
    try:
        return results.run_results(tag)
    except KeyError as e:
        raise HTTPException(404, str(e))


@app.get("/api/leaderboard")
def get_leaderboard(tags: str = ""):
    wanted = [t for t in tags.split(",") if t] or None
    return results.leaderboard(wanted)


@app.post("/api/compare")
def post_compare(body: CompareBody):
    try:
        return results.compare(body.arms)
    except (ValueError, KeyError) as e:
        raise HTTPException(400, str(e))


@app.get("/api/explainers")
def get_explainers():
    return {"metrics": explainers.METRICS, "lesson": explainers.LESSON_PANEL,
            "regimes": explainers.REGIME_NOTES}


@app.get("/api/health")
def health():
    return {"ok": True, "fitted_v1_ready": results.fitted_params("v1", train=False) is not None}


# ------------------------------------------------- static frontend (built)

if DIST.exists():
    app.mount("/assets", StaticFiles(directory=DIST / "assets"), name="assets")

    @app.get("/{path:path}")
    def spa(path: str):
        f = DIST / path
        if path and f.is_file():
            return FileResponse(f)
        return FileResponse(DIST / "index.html")
else:
    @app.get("/")
    def no_frontend():
        return JSONResponse({"error": "frontend not built — run delphi_web.bat "
                                      "(it builds webapp/web/dist on first start)"})
