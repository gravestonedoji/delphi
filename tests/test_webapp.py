"""Web dashboard backend tests — all OFFLINE (no LLM calls, no network needed).

Covers: the run-spec contract (validation, paired steps, resume detection),
the preprompt library, results math consistency with selfserve.metrics,
verdict generation, and the API surface via FastAPI's TestClient against the
real legacy run files in runs/.

Run from the project root:  python -m pytest tests/test_webapp.py -q
"""

from __future__ import annotations

import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

from selfserve import metrics
from webapp import explainers, preprompts, results, runspec, runsvc
from webapp.server import app

client = TestClient(app)


# ------------------------------------------------------------------ helpers

def make_spec(**over) -> dict:
    spec = {
        "tag": "web-test-spec", "name": "test", "world": "v1",
        "models": ["lab/model-a"], "preprompts": ["v1-default"],
        "seeds": [777], "steps_per_seed": 6, "stratify": True,
        "window": 120, "path_length": 400, "workers": 2, "reasoning_effort": "",
    }
    spec.update(over)
    return spec


def fake_records(n=60, seed=0, overconfident=True):
    """Synthetic graded records with the real schema's grading fields."""
    rng = np.random.default_rng(seed)
    recs = []
    for i in range(n):
        pt = float(rng.uniform(0.36, 0.69))
        if overconfident:
            p = 0.5 + np.sign(pt - 0.5 + rng.normal(0, 0.05)) * min(0.45, abs(pt - 0.5) * 3)
        else:
            p = pt
        recs.append({
            "step": 119 + i, "model_prob": float(np.clip(p, 0.01, 0.99)),
            "p_true": pt, "realized_outcome": float(rng.random() < pt),
            "regime_index": 1, "regime_name": "bull", "next_jumped": False,
            "regime_claim": "steady_uptrend", "weeks_since_change": 5,
            "baselines": {"coin_flip": 0.5, "drift": 0.55, "naive_momentum": 0.6,
                          "bayes_filter": float(np.clip(pt + rng.normal(0, 0.02), 0.01, 0.99))},
            "error": None,
        })
    return recs


# ------------------------------------------------------------------ runspec

def test_validate_spec_catches_problems():
    assert runspec.validate_spec(make_spec()) == []
    assert any("world" in p for p in runspec.validate_spec(make_spec(world="v3")))
    assert any("model" in p for p in runspec.validate_spec(make_spec(models=[])))
    assert any("preprompt" in p for p in runspec.validate_spec(make_spec(preprompts=["nope"])))
    assert any("seed" in p for p in runspec.validate_spec(make_spec(seeds=[1, 1])))
    assert any("steps" in p for p in runspec.validate_spec(make_spec(steps_per_seed=0)))
    assert any("path_length" in p for p in runspec.validate_spec(make_spec(path_length=50)))


def test_paired_steps_identical_across_arms_and_resume_topup(tmp_path, monkeypatch):
    """The fairness + resume core: every arm gets the SAME steps; a partial
    checkpoint shrinks 'missing' without changing 'expected'."""
    monkeypatch.setattr(runspec, "RUNS", tmp_path)
    spec = make_spec(models=["lab/a", "lab/b"], preprompts=["v1-default"])
    paths = runspec.generate_paths(spec)
    expected = runspec.expected_steps(spec, paths)
    plan = runspec.build_plan(spec, expected)
    assert len(plan) == 2
    assert plan[0]["missing"] == plan[1]["missing"] == expected[777]

    # simulate two finished forecasts for arm a, then re-plan
    ck = tmp_path / f"web-test-spec_lab_a__v1-default_s777.jsonl"
    with open(ck, "w", encoding="utf-8") as fh:
        for t in expected[777][:2]:
            fh.write(json.dumps({"step": t, "model_prob": 0.5}) + "\n")
    plan2 = runspec.build_plan(spec, expected)
    a = next(u for u in plan2 if u["model_id"] == "lab/a")
    b = next(u for u in plan2 if u["model_id"] == "lab/b")
    assert a["done"] == 2 and a["missing"] == expected[777][2:]
    assert b["done"] == 0 and a["expected"] == b["expected"] == len(expected[777])


def test_paths_are_deterministic():
    spec = make_spec()
    p1 = runspec.generate_paths(spec)[777]
    p2 = runspec.generate_paths(spec)[777]
    assert [b.close for b in p1.bars] == [b.close for b in p2.bars]


def test_spec_config_resolves_library_prompt():
    from delphi.forecaster import load_system_prompt
    preprompts.bootstrap()
    cfg = runspec.spec_config(make_spec(), "lab/a", "v1-default", 777)
    assert cfg.prompt_mode == "library/v1-default"
    assert "forecast_probability" in load_system_prompt(cfg)


def test_make_tag_unique():
    t1 = runspec.make_tag("My Run!")
    assert t1.startswith("web-my-run")
    assert not runspec.status_path(t1).exists()


# ------------------------------------------------------------------ prompts

@pytest.fixture()
def tmp_library(tmp_path, monkeypatch):
    lib = tmp_path / "library"
    monkeypatch.setattr(preprompts, "PROMPT_LIBRARY", lib)
    monkeypatch.setattr(preprompts, "INDEX", lib / "index.json")
    monkeypatch.setattr(preprompts, "MARKET_TXT", runspec.PROMPT_LIBRARY.parent / "market.txt")
    return lib


def test_preprompt_crud(tmp_library):
    preprompts.bootstrap()
    preprompts.bootstrap()  # idempotent
    lst = preprompts.list_prompts()
    assert [p["slug"] for p in lst] == ["v1-default"]
    assert lst[0]["builtin"] and "forecast_probability" in lst[0]["text"]

    meta = preprompts.create_prompt("Humble v2", "Be humble.\nReturn JSON.", "test")
    assert meta["slug"] == "humble-v2"
    preprompts.update_prompt("humble-v2", text="Be very humble.")
    assert "very humble" in next(p["text"] for p in preprompts.list_prompts()
                                 if p["slug"] == "humble-v2")
    with pytest.raises(ValueError):
        preprompts.update_prompt("v1-default", text="hack")  # builtin read-only
    with pytest.raises(ValueError):
        preprompts.delete_prompt("v1-default")
    preprompts.delete_prompt("humble-v2")
    assert [p["slug"] for p in preprompts.list_prompts()] == ["v1-default"]
    # the txt survives deletion so old runs can still RESUME
    assert (tmp_library / "humble-v2.txt").exists()


# ------------------------------------------------------------------ results

def test_baseline_metrics_matches_selfserve_metrics():
    """The web baseline math must agree with the existing selfserve.metrics
    semantics on the same numbers (here: grading the bayes column both ways)."""
    recs = fake_records()
    m_web = results._baseline_metrics(recs, "bayes_filter")
    swapped = [{**r, "model_prob": r["baselines"]["bayes_filter"]} for r in recs]
    m_ref = metrics(swapped)
    assert m_web["cal_err"] == pytest.approx(m_ref["cal_err"])
    assert m_web["overconf"] == pytest.approx(m_ref["overconf"])
    assert m_web["capture"] == pytest.approx(m_ref["capture"])


def test_per_regime_slice_partitions_records():
    recs = fake_records()
    out = results.per_regime_slice(recs)
    assert sum(r["n"] for r in out) == len(recs)
    bull = next(r for r in out if r["regime"] == "bull")
    assert bull["n"] == len(recs) and 0 <= bull["avg_cal_err"] <= 0.5


def test_verdicts_read_the_numbers():
    over = fake_records(overconfident=True)
    perfect = fake_records(overconfident=False)
    assert "overconfident" in explainers.verdict_overconfidence(over)
    v_perfect = explainers.verdict_overconfidence(perfect)
    assert "overconfident by" not in v_perfect
    m_over = metrics(over)
    m_perfect = metrics(perfect)
    assert m_perfect["cal_err"] < m_over["cal_err"]
    assert "ceiling" in explainers.verdict_calibration(m_perfect).lower() or \
           "better than the coin" in explainers.verdict_calibration(m_perfect)
    para = explainers.run_paragraph("t", "v1", {"a": m_over}, {"a": over})
    assert "graded forecasts" in para


# ------------------------------------------------------------------ the API

def test_api_health_and_explainers():
    assert client.get("/api/health").json()["ok"] is True
    ex = client.get("/api/explainers").json()
    assert "cal_err" in ex["metrics"] and "lesson" in ex


def test_api_models_roundtrip(tmp_path, monkeypatch):
    src = runsvc.MODELS_TXT.read_text(encoding="utf-8")
    f = tmp_path / "models.txt"
    f.write_text(src, encoding="utf-8")
    monkeypatch.setattr(runsvc, "MODELS_TXT", f)

    d = client.get("/api/models").json()
    ids = [m["id"] for m in d["models"]]
    assert "deepseek/deepseek-v4-flash" in ids

    # remove one + add one: comments and order survive for the kept lines
    new_ids = [i for i in ids if i != "moonshotai/kimi-k2-0905"] + ["lab/new-model"]
    d2 = client.put("/api/models", json={"models": new_ids}).json()
    ids2 = [m["id"] for m in d2["models"]]
    assert "moonshotai/kimi-k2-0905" not in ids2 and "lab/new-model" in ids2
    text = f.read_text(encoding="utf-8")
    assert "incumbent" in text          # inline comment preserved
    assert "# alternates / future:" in text  # comment block preserved


def test_api_preprompts_guardrails():
    r = client.put("/api/preprompts/v1-default", json={"text": "hack"})
    assert r.status_code == 400
    r = client.delete("/api/preprompts/v1-default")
    assert r.status_code == 400
    r = client.put("/api/preprompts/does-not-exist", json={"name": "x"})
    assert r.status_code == 404


def test_api_estimate_counts_calls_exactly():
    body = {"name": "t", "world": "v1", "models": ["lab/a", "lab/b"],
            "preprompts": ["v1-default"], "seeds": [777, 888],
            "steps_per_seed": 6, "stratify": True, "window": 120,
            "path_length": 400, "workers": 2, "reasoning_effort": ""}
    d = client.post("/api/estimate", json=body).json()
    assert d["valid"] is True
    # 2 models x 1 preprompt x 2 seeds x ~6 steps; stratified dedupe can trim
    assert d["n_arms"] == 2
    assert d["total_calls"] == d["calls_per_arm"] * 2
    assert 0 < d["calls_per_arm"] <= 12
    assert d["tokens_in_per_call"] > 500


def test_api_estimate_reports_problems():
    body = {"name": "t", "world": "v1", "models": [], "preprompts": ["v1-default"],
            "seeds": [1], "steps_per_seed": 5, "stratify": True, "window": 120,
            "path_length": 400, "workers": 2, "reasoning_effort": ""}
    d = client.post("/api/estimate", json=body).json()
    assert d["valid"] is False and d["problems"]


def test_api_discovers_legacy_runs():
    runs = {r["tag"]: r for r in client.get("/api/runs").json()["runs"]}
    assert "showdown" in runs and "haiku_stack" in runs
    assert runs["showdown"]["state"] == "DONE"
    assert runs["showdown"]["total"] == 1500
    detail = client.get("/api/runs/showdown").json()
    assert detail["state"] == "DONE" and len(detail["units"]) == 15


def test_api_resume_guards():
    assert client.post("/api/runs/showdown/resume").status_code == 404  # legacy: no spec
    assert client.get("/api/runs/no-such-run").status_code == 404


def test_count_error_lines(tmp_path):
    ck = tmp_path / "ck.jsonl"
    ck.write_text(
        json.dumps({"step": 1, "model_prob": 0.6, "error": None}) + "\n"
        + json.dumps({"step": 2, "model_prob": 0.5, "error": "APIError: boom"}) + "\n"
        # an "error"-looking phrase INSIDE a string value must not count:
        + json.dumps({"step": 3, "model_prob": 0.7, "error": None,
                      "analytical_reasoning": 'mentions "error": "fake" in prose'}) + "\n",
        encoding="utf-8")
    assert runsvc.count_error_lines(str(ck)) == 1
    assert runsvc.count_error_lines(str(tmp_path / "missing.jsonl")) == 0


def test_runs_list_reports_error_counts():
    runs = {r["tag"]: r for r in client.get("/api/runs").json()["runs"]}
    # the showdown's rate-limited llama unit: 300 failed calls, now surfaced
    assert runs["showdown"]["errors"] == 300
    detail = client.get("/api/runs/showdown").json()
    llama = [u for u in detail["units"] if "llama" in u["model"]]
    assert all(u["live_errors"] == 100 for u in llama)


def test_retry_failed_clears_only_error_records(tmp_path, monkeypatch):
    monkeypatch.setattr(runspec, "RUNS", tmp_path)
    monkeypatch.setattr(runspec, "WEB", tmp_path / "web")
    runspec.WEB.mkdir()
    spawned = []
    monkeypatch.setattr(runsvc, "spawn_runner", lambda tag: spawned.append(tag) or 4242)

    spec = make_spec(tag="web-rt", models=["lab/a"])
    runspec.save_spec(dict(spec))
    ck = tmp_path / "web-rt_lab_a__v1-default_s777.jsonl"
    rows = [{"step": 1, "model_prob": 0.6, "error": None},
            {"step": 2, "model_prob": 0.5, "error": "APIError: boom"},
            {"step": 3, "model_prob": 0.5, "error": "Timeout"}]
    ck.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    runspec.status_path("web-rt").write_text(json.dumps({
        "pid": -1, "finished_at": 123.0,
        "units": [{"model": "lab/a + v1-default", "seed": 777,
                   "checkpoint": str(ck), "expected": 3, "done": 3}],
    }), encoding="utf-8")

    out = runsvc.retry_failed("web-rt")
    assert out["cleared"] == 2 and out["pid"] == 4242 and spawned == ["web-rt"]
    kept = [json.loads(l) for l in ck.read_text(encoding="utf-8").splitlines()]
    assert [r["step"] for r in kept] == [1]  # the good record survived

    # nothing left to retry -> no relaunch
    out2 = runsvc.retry_failed("web-rt")
    assert out2["cleared"] == 0 and out2["pid"] is None and spawned == ["web-rt"]


def test_api_retry_failed_guards():
    assert client.post("/api/runs/showdown/retry_failed").status_code == 404  # legacy
    assert client.post("/api/runs/no-such-run/retry_failed").status_code == 404


@pytest.mark.slow
def test_api_results_on_real_showdown_data():
    """End-to-end results math on the real showdown checkpoints (offline)."""
    d = client.get("/api/runs/showdown/results").json()
    assert d["world"] == "v1"
    # 4 graded arms (the rate-limited llama unit had zero good records)
    assert len(d["arms"]) == 4
    haiku = d["arms"]["anthropic/claude-haiku-4.5"]
    assert haiku["metrics"]["n"] == 300
    # must reproduce the published §12 leaderboard numbers
    assert haiku["metrics"]["cal_err"] == pytest.approx(0.0658, abs=2e-4)
    assert haiku["metrics"]["capture"] == pytest.approx(0.409, abs=2e-3)
    # the always-shown ladder, FittedHMM included
    for b in ("coin_flip", "drift", "naive_momentum", "fitted_hmm", "bayes_filter"):
        assert b in d["baselines"], b
    assert d["baselines"]["bayes_filter"]["capture"] == pytest.approx(1.0, abs=1e-6)
    assert 0.2 <= d["baselines"]["fitted_hmm"]["capture"] <= 1.0
    # reliability bins + verdicts + paragraph exist for the newbie screen
    assert len(haiku["reliability"]) >= 3
    assert "overconf" in haiku["verdicts"]["overconfidence"] or \
           "confident" in haiku["verdicts"]["overconfidence"]
    assert d["paragraph"] and d["lesson"]["title"]


@pytest.mark.slow
def test_api_compare_paired_arms():
    body = {"arms": [{"tag": "haiku_stack", "label": "control"},
                     {"tag": "haiku_stack", "label": "lessons"}]}
    d = client.post("/api/compare", json=body).json()
    assert d["paired"] is True
    assert len(d["per_seed_deltas"]) == 5
    # §13.1: lessons helped in 5/5 seeds (control minus lessons > 0)
    assert all(x["delta_cal_err"] > 0 for x in d["per_seed_deltas"])
    # refuse nonsense
    r = client.post("/api/compare", json={"arms": [{"tag": "haiku_stack", "label": "nope"},
                                                   {"tag": "haiku_stack", "label": "control"}]})
    assert r.status_code == 400
