"""Results computation for the web dashboard — the backend computes EVERYTHING;
the frontend only displays.

All scoring reuses the existing machinery: selfserve.metrics for the headline
numbers, delphi.report.build_report for reliability/regime/confidence detail,
delphi.hmm for the FittedHMM baseline (trained once per world on a separate
20k-bar path, EM params cached to disk — the regrade_hmm.py protocol).
"""

from __future__ import annotations

import json
import math
import threading
from functools import lru_cache
from pathlib import Path as FsPath

import numpy as np

from delphi.forecaster import load_checkpoint
from delphi.generator import generate_path
from delphi.hmm import FittedHMM, HMMParams
from delphi.report import build_report
from delphi.scoring import brier_score
from selfserve import good, metrics
from . import explainers, runspec, runsvc

CACHE_DIR = runspec.WEB / "cache"
_fit_lock = threading.Lock()


def clean_nan(obj):
    """JSON-safe payloads: NaN/inf (e.g. an empty slice's mean) become null —
    the frontend renders null as '–'."""
    if isinstance(obj, dict):
        return {k: clean_nan(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean_nan(x) for x in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        f = float(obj)
        return f if math.isfinite(f) else None
    return obj


# ------------------------------------------------------------- FittedHMM

def _fitted_cache_file(world: str) -> FsPath:
    return CACHE_DIR / f"fitted_hmm_{world}.json"


def fitted_params(world: str, train: bool = True) -> HMMParams | None:
    """EM params for the 'realistic quant', one per world, cached to disk.
    First training takes ~a minute; afterwards it loads instantly."""
    f = _fitted_cache_file(world)
    if f.exists():
        d = json.loads(f.read_text(encoding="utf-8"))
        return HMMParams(T=np.array(d["T"]), mu=np.array(d["mu"]),
                         sig=np.array(d["sig"]), pi=np.array(d["pi"]),
                         loglik=d["loglik"],
                         # caches written before fit-health existed load as-is
                         converged=d.get("converged", True),
                         n_iter=d.get("n_iter", 0))
    if not train:
        return None
    with _fit_lock:
        if f.exists():  # another thread finished while we waited
            return fitted_params(world, train=False)
        fitted = FittedHMM.train(runspec.base_config(world))
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        p = fitted.p
        f.write_text(json.dumps({
            "T": p.T.tolist(), "mu": p.mu.tolist(), "sig": p.sig.tolist(),
            "pi": p.pi.tolist(), "loglik": p.loglik,
            "converged": p.converged, "n_iter": p.n_iter,
        }), encoding="utf-8")
        return p


def warm_fitted_async(world: str = "v1") -> None:
    """Kick off EM training in the background at server start so the first
    Results view doesn't pay the minute."""
    threading.Thread(target=lambda: fitted_params(world), daemon=True).start()


@lru_cache(maxsize=64)
def _fitted_path_p(world: str, seed: int, path_length: int) -> tuple:
    """FittedHMM filtered P(up) for every step of one world path (cached)."""
    import dataclasses
    cfg = dataclasses.replace(runspec.base_config(world), seed=seed,
                              path_length=path_length)
    path = generate_path(cfg)
    fitted = FittedHMM(fitted_params(world))
    return tuple(fitted.filter_path(path.log_returns()))


def fitted_probs(world: str, seed: int, path_length: int, steps: list[int]) -> np.ndarray:
    arr = np.array(_fitted_path_p(world, seed, path_length))
    return arr[np.array(steps, dtype=int)]


# ------------------------------------------------------------- record access

def arm_groups(tag: str) -> dict[str, dict[int, str]]:
    """{arm label: {seed: checkpoint path}} from a run's status units."""
    detail = runsvc.run_detail(tag)
    groups: dict[str, dict[int, str]] = {}
    for u in detail["units"]:
        groups.setdefault(u["model"], {})[int(u["seed"])] = u["checkpoint"]
    return groups


def arm_records(tag: str) -> dict[str, dict[int, list[dict]]]:
    """{arm label: {seed: [good records]}} — error/fallback rows excluded."""
    out: dict[str, dict[int, list[dict]]] = {}
    for label, seeds in arm_groups(tag).items():
        for seed, ck in seeds.items():
            if FsPath(ck).exists():
                recs = good(load_checkpoint(ck))
                if recs:
                    out.setdefault(label, {})[seed] = recs
    return out


def _run_world_and_spec(tag: str) -> tuple[str, dict | None]:
    detail = runsvc.run_detail(tag)
    return detail.get("world", "v1"), detail.get("spec")


def _run_cfg(world: str, spec: dict | None):
    import dataclasses
    base = runspec.base_config(world)
    if spec:
        return dataclasses.replace(
            base, window=spec.get("window", base.window),
            path_length=spec.get("path_length", base.path_length))
    return base


# ------------------------------------------------------------- metric blocks

def _baseline_metrics(records: list[dict], key: str) -> dict:
    """selfserve.metrics semantics applied to a stored baseline column."""
    p = np.array([r["baselines"][key] for r in records])
    pt = np.array([r["p_true"] for r in records])
    bay = np.array([r["baselines"]["bayes_filter"] for r in records])
    out = np.array([r["realized_outcome"] for r in records])
    coin = float(np.mean(np.abs(0.5 - pt)))
    ce = float(np.mean(np.abs(p - pt)))
    bce = float(np.mean(np.abs(bay - pt)))
    return {
        "n": len(records), "cal_err": ce,
        "overconf": float(np.mean(np.abs(p - 0.5) > np.abs(pt - 0.5))),
        "capture": (coin - ce) / max(coin - bce, 1e-9),
        "brier": float(np.mean([brier_score(x, o) for x, o in zip(p, out)])),
    }


def _array_metrics(p: np.ndarray, records: list[dict]) -> dict:
    """Same, for a probability array not stored in the records (FittedHMM)."""
    pt = np.array([r["p_true"] for r in records])
    bay = np.array([r["baselines"]["bayes_filter"] for r in records])
    out = np.array([r["realized_outcome"] for r in records])
    coin = float(np.mean(np.abs(0.5 - pt)))
    ce = float(np.mean(np.abs(p - pt)))
    bce = float(np.mean(np.abs(bay - pt)))
    return {
        "n": len(records), "cal_err": ce,
        "overconf": float(np.mean(np.abs(p - 0.5) > np.abs(pt - 0.5))),
        "capture": (coin - ce) / max(coin - bce, 1e-9),
        "brier": float(np.mean([brier_score(x, o) for x, o in zip(p, out)])),
    }


def baseline_rows(world: str, spec: dict | None,
                  by_seed: dict[int, list[dict]]) -> dict[str, dict]:
    """The always-shown ladder: coin, drift, momentum, FittedHMM, OracleFilter
    (every stored baseline column appears automatically; FittedHMM is computed
    from the cached EM filter at the same steps)."""
    pooled = [r for v in by_seed.values() for r in v]
    if not pooled:
        return {}
    rows = {}
    for key in pooled[0]["baselines"].keys():
        rows[key] = _baseline_metrics(pooled, key)
    # FittedHMM: per seed (each seed is its own path), pooled in record order
    path_length = (spec or {}).get("path_length", 4000)
    fit_chunks, rec_chunks = [], []
    for seed, recs in by_seed.items():
        steps = [r["step"] for r in recs]
        fit_chunks.append(fitted_probs(world, seed, path_length, steps))
        rec_chunks.append(recs)
    rows["fitted_hmm"] = _array_metrics(
        np.concatenate(fit_chunks), [r for c in rec_chunks for r in c])
    return rows


def per_regime_slice(records: list[dict]) -> list[dict]:
    """Error/confidence broken out by the TRUE hidden regime (summary.md §2)."""
    out = []
    for name in ("euphoria", "bull", "chop", "bear", "crash"):
        sub = [r for r in records if r["regime_name"] == name]
        if not sub:
            out.append({"regime": name, "n": 0,
                        "note": explainers.REGIME_NOTES.get(name, "")})
            continue
        p = np.array([r["model_prob"] for r in sub])
        pt = np.array([r["p_true"] for r in sub])
        out.append({
            "regime": name, "n": len(sub),
            "avg_model_prob": float(p.mean()),
            "avg_p_true": float(pt.mean()),
            "avg_confidence": float(np.mean(np.abs(p - 0.5))),
            "avg_cal_err": float(np.mean(np.abs(p - pt))),
            "note": explainers.REGIME_NOTES.get(name, ""),
        })
    return out


def arm_block(label: str, by_seed: dict[int, list[dict]], cfg) -> dict:
    """Everything the results screen shows for one arm."""
    pooled = [r for v in by_seed.values() for r in v]
    m = metrics(pooled)
    rep = build_report(pooled, cfg).summary
    calm = rep["regime_slice"]["calm"]
    turb = rep["regime_slice"]["turbulent"]
    return {
        "label": label,
        "metrics": m,
        "brier": rep["brier"]["model"],
        "oracle_brier": rep["brier"]["oracle_p_true"],
        "gap_to_oracle": rep["gap_to_oracle"],
        "reliability": rep["reliability_curve"],
        "confidence": rep["confidence"],
        "regime_slice": rep["regime_slice"],
        "per_regime": per_regime_slice(pooled),
        "regime_belief": rep["regime_belief"],
        "per_seed": {str(s): metrics(v) for s, v in by_seed.items()},
        "n_errors": 0,  # filled by caller (errors were filtered out upstream)
        "verdicts": {
            "calibration": explainers.verdict_calibration(m),
            "overconfidence": explainers.verdict_overconfidence(pooled),
            "capture": explainers.verdict_capture(m),
            "brier_contrast": explainers.verdict_brier_contrast(
                rep["brier"]["model"], rep["brier"].get("coin_flip", 0.25),
                m["cal_err"], m["coin_err"]),
            "conviction_shift": explainers.verdict_conviction_shift(
                calm["avg_confidence"], turb["avg_confidence"])
            if calm["n"] and turb["n"] else "",
        },
    }


def run_results(tag: str) -> dict:
    """The full results payload for one run."""
    world, spec = _run_world_and_spec(tag)
    cfg = _run_cfg(world, spec)
    detail = runsvc.run_detail(tag)
    by_arm = arm_records(tag)

    # error counts per arm (errors are excluded from grading, but reported)
    err_counts = {}
    for label, seeds in arm_groups(tag).items():
        n_err = 0
        for ck in seeds.values():
            if FsPath(ck).exists():
                n_err += sum(1 for r in load_checkpoint(ck) if r.get("error"))
        err_counts[label] = n_err

    arms = {}
    for label, by_seed in by_arm.items():
        block = arm_block(label, by_seed, cfg)
        block["n_errors"] = err_counts.get(label, 0)
        arms[label] = block

    # baselines from the reference arm (paired steps ⇒ identical across arms)
    baselines = {}
    if by_arm:
        ref_label = max(by_arm, key=lambda k: sum(len(v) for v in by_arm[k].values()))
        baselines = baseline_rows(world, spec, by_arm[ref_label])

    pooled_by_arm = {l: [r for v in s.values() for r in v] for l, s in by_arm.items()}
    return clean_nan({
        "tag": tag,
        "name": detail["name"],
        "world": world,
        "state": detail["state"],
        "spec": spec,
        "arms": arms,
        "baselines": baselines,
        "paragraph": explainers.run_paragraph(
            detail["name"], world,
            {l: a["metrics"] for l, a in arms.items()}, pooled_by_arm),
        "lesson": explainers.LESSON_PANEL,
        "explainers": explainers.METRICS,
    })


def leaderboard(tags: list[str] | None = None) -> dict:
    """Cross-run leaderboard: one row per (run, arm), the baseline ladder pooled
    over each run's reference steps (weighted by n)."""
    runs = runsvc.discover_runs()
    if tags:
        runs = [r for r in runs if r["tag"] in tags]
    rows, base_acc = [], {}
    base_n = 0
    worlds = set()
    for r in runs:
        try:
            world, spec = _run_world_and_spec(r["tag"])
            by_arm = arm_records(r["tag"])
        except Exception:
            continue
        if not by_arm:
            continue
        worlds.add(world)
        for label, by_seed in by_arm.items():
            pooled = [x for v in by_seed.values() for x in v]
            m = metrics(pooled)
            rows.append({"tag": r["tag"], "run": r["name"], "world": world,
                         "arm": label, **m})
        ref = max(by_arm, key=lambda k: sum(len(v) for v in by_arm[k].values()))
        b = baseline_rows(world, spec, by_arm[ref])
        n = b.get("coin_flip", {}).get("n", 0)
        for k, v in b.items():
            acc = base_acc.setdefault(k, {"cal_err": 0.0, "overconf": 0.0,
                                          "capture": 0.0, "brier": 0.0, "n": 0})
            acc["cal_err"] += v["cal_err"] * n
            acc["overconf"] += v["overconf"] * n
            acc["capture"] += v["capture"] * n
            acc["brier"] += v["brier"] * n
            acc["n"] += n
        base_n += n
    baselines = {}
    for k, acc in base_acc.items():
        if acc["n"]:
            baselines[k] = {k2: acc[k2] / acc["n"]
                            for k2 in ("cal_err", "overconf", "capture", "brier")}
            baselines[k]["n"] = acc["n"]
    rows.sort(key=lambda x: x["cal_err"])
    return clean_nan({"rows": rows, "baselines": baselines,
                      "mixed_worlds": len(worlds) > 1,
                      "explainers": explainers.METRICS,
                      "lesson": explainers.LESSON_PANEL})


def compare(arms: list[dict]) -> dict:
    """Side-by-side of 2+ arms (each {tag, label}); refuses to mix worlds.
    The key use case: same model, different preprompt, same run (paired)."""
    if len(arms) < 2:
        raise ValueError("pick at least two arms to compare")
    worlds = set()
    blocks = []
    for a in arms:
        world, spec = _run_world_and_spec(a["tag"])
        worlds.add(world)
        by_arm = arm_records(a["tag"])
        if a["label"] not in by_arm:
            raise KeyError(f"arm {a['label']!r} not found in run {a['tag']!r}")
        cfg = _run_cfg(world, spec)
        block = arm_block(a["label"], by_arm[a["label"]], cfg)
        block["tag"] = a["tag"]
        block["world"] = world
        blocks.append(block)
    if len(worlds) > 1:
        raise ValueError("cannot compare arms from different worlds "
                         "(v1 and v2 grades are not comparable)")

    # paired iff same tag (identical seeds+steps by construction)
    paired = len({a["tag"] for a in arms}) == 1
    ref = blocks[0]
    deltas = []
    for b in blocks[1:]:
        deltas.append({
            "label": b["label"], "vs": ref["label"],
            "delta_cal_err": b["metrics"]["cal_err"] - ref["metrics"]["cal_err"],
            "delta_overconf": b["metrics"]["overconf"] - ref["metrics"]["overconf"],
            "delta_capture": b["metrics"]["capture"] - ref["metrics"]["capture"],
            "delta_brier": b["brier"] - ref["brier"],
        })
    # per-seed paired deltas (the clean sign test) when applicable
    per_seed_deltas = []
    if paired and len(blocks) == 2:
        a, b = blocks[0], blocks[1]
        for s in a["per_seed"]:
            if s in b["per_seed"]:
                per_seed_deltas.append({
                    "seed": int(s),
                    "delta_cal_err": a["per_seed"][s]["cal_err"] - b["per_seed"][s]["cal_err"],
                })
    return clean_nan({"arms": blocks, "deltas": deltas, "paired": paired,
                      "per_seed_deltas": per_seed_deltas,
                      "world": next(iter(worlds)),
                      "explainers": explainers.METRICS})
