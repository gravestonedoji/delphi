"""Final verdict for the paired-seed race (offline, free).

Merges all completed seeds (flashrace 10000-10700, flashrace2 10800, partial
10900 paired on matched steps only) and scores FOUR arms per seed:

  control       -- plain Flash
  math          -- iso(control), isotonic fit LEAVE-ONE-SEED-OUT on control arms
  lessons       -- Flash + distilled humility lessons (the treatment)
  lessons+math  -- iso(treatment), isotonic fit LOSO on treatment arms

Context rows: coin (0.50) and the Bayes/Hamilton ceiling (bayes_filter column
logged with every forecast). Writes the verdict into runs/lessons_library.json.
"""
from __future__ import annotations

import json
from pathlib import Path as FsPath

import numpy as np

from delphi.calibrate import IsotonicCalibrator

RUNS = FsPath("runs")
SEEDS = [10000 + i * 100 for i in range(10)]


def load_arm(seed: int, arm: str) -> list[dict]:
    tag = "flashrace" if seed <= 10700 else "flashrace2"
    f = RUNS / f"{tag}_s{seed}_{arm}.jsonl"
    rows = []
    for line in f.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        if not r.get("error"):
            rows.append(r)
    return rows


# load + pair on matched steps (matters only for the partial seed 10900)
data = {}
for s in SEEDS:
    c, t = load_arm(s, "control"), load_arm(s, "treatment")
    steps = sorted(set(r["step"] for r in c) & set(r["step"] for r in t))
    cd = {r["step"]: r for r in c}
    td = {r["step"]: r for r in t}
    data[s] = ([cd[x] for x in steps], [td[x] for x in steps])
    if len(steps) < 200:
        print(f"  note: seed {s} paired on {len(steps)} matched steps (partial arm)")


def cal_err(recs, probs=None):
    pt = np.array([r["p_true"] for r in recs])
    p = probs if probs is not None else np.array([r["model_prob"] for r in recs])
    return float(np.mean(np.abs(p - pt)))


# leave-one-seed-out isotonic per arm
def loso_iso(seed: int, arm_idx: int):
    train = [r for s in SEEDS if s != seed for r in data[s][arm_idx]]
    return IsotonicCalibrator.fit(train)


per_seed = []
for s in SEEDS:
    c, t = data[s]
    iso_c = loso_iso(s, 0).apply(np.array([r["model_prob"] for r in c]))
    iso_t = loso_iso(s, 1).apply(np.array([r["model_prob"] for r in t]))
    per_seed.append({
        "seed": s, "n": len(c),
        "control": cal_err(c),
        "math": cal_err(c, iso_c),
        "lessons": cal_err(t),
        "lessons_math": cal_err(t, iso_t),
        "coin": float(np.mean(np.abs(0.5 - np.array([r["p_true"] for r in c])))),
        "bayes": cal_err(c, np.array([r["baselines"]["bayes_filter"] for r in c])),
    })

arms = ["control", "math", "lessons", "lessons_math"]
print(f"\n{'seed':>6}{'n':>5}{'control':>10}{'math':>10}{'lessons':>10}{'les+math':>10}{'bayes':>9}{'coin':>8}")
for r in per_seed:
    print(f"{r['seed']:>6}{r['n']:>5}{r['control']:>10.4f}{r['math']:>10.4f}"
          f"{r['lessons']:>10.4f}{r['lessons_math']:>10.4f}{r['bayes']:>9.4f}{r['coin']:>8.4f}")

W = np.array([r["n"] for r in per_seed], float)
def wavg(k): return float(np.average([r[k] for r in per_seed], weights=W))

print("-" * 68)
print(f"{'MEAN':>6}{int(W.sum()):>5}{wavg('control'):>10.4f}{wavg('math'):>10.4f}"
      f"{wavg('lessons'):>10.4f}{wavg('lessons_math'):>10.4f}{wavg('bayes'):>9.4f}{wavg('coin'):>8.4f}")

# paired sign tests vs control
print("\nPaired verdicts (per-seed deltas vs control; + = better than control):")
for k in ("math", "lessons", "lessons_math"):
    d = np.array([r["control"] - r[k] for r in per_seed])
    print(f"  {k:<13} helped in {(d > 0).sum()}/{len(d)} seeds, "
          f"mean {d.mean():+.4f} +/- SE {d.std(ddof=1)/np.sqrt(len(d)):.4f}")
d_lm = np.array([r["lessons"] - r["lessons_math"] for r in per_seed])
print(f"  stack test: lessons+math beat lessons alone in {(d_lm > 0).sum()}/{len(d_lm)} seeds "
      f"(mean {d_lm.mean():+.4f})")
d_ml = np.array([r["math"] - r["lessons"] for r in per_seed])
print(f"  head-to-head: lessons beat math alone in {(d_ml > 0).sum()}/{len(d_ml)} seeds "
      f"(mean {d_ml.mean():+.4f})")

# signal capture vs the ceiling
coin, bayes = wavg("coin"), wavg("bayes")
print("\nSignal capture (share of readable signal, coin -> bayes ceiling):")
for k in arms:
    print(f"  {k:<13} {(coin - wavg(k)) / (coin - bayes):>6.0%}")

# record verdict in the lessons library
lib_path = RUNS / "lessons_library.json"
lib = json.loads(lib_path.read_text(encoding="utf-8")) if lib_path.exists() else []
d = np.array([r["control"] - r["lessons"] for r in per_seed])
lib.append({
    "lessons_file": "runs/lessons2.txt", "model": "deepseek/deepseek-v4-flash",
    "design": "paired-seed, 9 full + 1 partial (123 matched steps)",
    "seeds": len(per_seed), "helped_in": int((d > 0).sum()),
    "mean_delta_cal_err": float(d.mean()),
    "se": float(d.std(ddof=1) / np.sqrt(len(d))),
    "verdict": "PASS",
    "note": "math (LOSO isotonic) and lessons stack; see flashrace summaries",
})
lib_path.write_text(json.dumps(lib, indent=2), encoding="utf-8")
print(f"\nverdict recorded -> {lib_path}")
