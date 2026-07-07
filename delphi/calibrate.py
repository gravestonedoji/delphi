"""Isotonic calibration layer -- the statistical half of "self-learning".

The lesson loop tries to fix overclaiming with prose; this fixes it with math.
Fit a monotonic remapping from the model's RAW stated probability to the truth
("when the model says 0.65, p_true averages 0.57 -> remap 0.65 to 0.57"), trained
on graded forecasts from training seeds, validated on held-out seeds. Sits on top
of the LLM, improves monotonically as graded history accumulates, cannot oscillate.

Fitting target is p_true (low variance), available only in the synthetic world --
exactly the asset Delphi exists to provide. (On real data you would fit to realized
outcomes instead; same machinery, noisier target.)

Implementation: classic pool-adjacent-violators (PAV), no sklearn dependency.
"""

from __future__ import annotations

import json
from pathlib import Path as FsPath
from typing import List, Optional, Tuple

import numpy as np

PROB_FLOOR, PROB_CEIL = 0.01, 0.99


def fit_isotonic(x: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """PAV: least-squares nondecreasing fit of y on x.
    Returns (unique_x, fitted_y) -- predict via np.interp(p, unique_x, fitted_y)."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    order = np.argsort(x)
    xs, ys = x[order], y[order]
    ux, inv = np.unique(xs, return_inverse=True)
    means = np.bincount(inv, weights=ys) / np.bincount(inv)
    weights = np.bincount(inv).astype(float)

    # pool adjacent violators over the unique-x blocks
    val: List[float] = []
    wt: List[float] = []
    cnt: List[int] = []  # how many unique-x points each block spans
    for m, w in zip(means, weights):
        val.append(float(m)); wt.append(float(w)); cnt.append(1)
        while len(val) > 1 and val[-2] > val[-1]:
            merged = (val[-2] * wt[-2] + val[-1] * wt[-1]) / (wt[-2] + wt[-1])
            wt[-2] += wt[-1]; cnt[-2] += cnt[-1]; val[-2] = merged
            del val[-1], wt[-1], cnt[-1]
    fitted = np.repeat(val, cnt)
    return ux, fitted


class IsotonicCalibrator:
    def __init__(self, ux: np.ndarray, fy: np.ndarray):
        self.ux, self.fy = np.asarray(ux, float), np.asarray(fy, float)

    @classmethod
    def fit(cls, records: List[dict], target: str = "p_true") -> "IsotonicCalibrator":
        rows = [r for r in records if not r.get("error")]
        x = np.array([r["model_prob"] for r in rows])
        y = np.array([r[target] for r in rows])
        return cls(*fit_isotonic(x, y))

    def apply(self, p) -> np.ndarray:
        out = np.interp(np.asarray(p, float), self.ux, self.fy)
        return np.clip(out, PROB_FLOOR, PROB_CEIL)

    def save(self, path: str) -> None:
        FsPath(path).write_text(
            json.dumps({"ux": self.ux.tolist(), "fy": self.fy.tolist()}), encoding="utf-8")

    @classmethod
    def load(cls, path: str) -> "IsotonicCalibrator":
        d = json.loads(FsPath(path).read_text(encoding="utf-8"))
        return cls(np.array(d["ux"]), np.array(d["fy"]))


def evaluate(records: List[dict], cal: Optional[IsotonicCalibrator]) -> dict:
    """Raw vs calibrated metrics on a set of graded records (held-out for honesty)."""
    rows = [r for r in records if not r.get("error")]
    p = np.array([r["model_prob"] for r in rows])
    pt = np.array([r["p_true"] for r in rows])
    o = np.array([r["realized_outcome"] for r in rows])
    out = {
        "n": len(rows),
        "raw_cal_err": float(np.mean(np.abs(p - pt))),
        "raw_brier": float(np.mean((p - o) ** 2)),
        "oracle_brier": float(np.mean((pt - o) ** 2)),
    }
    if cal is not None:
        q = cal.apply(p)
        out["iso_cal_err"] = float(np.mean(np.abs(q - pt)))
        out["iso_brier"] = float(np.mean((q - o) ** 2))
    return out


def _load_records(paths: List[str]) -> List[dict]:
    records: List[dict] = []
    for f in paths:
        payload = json.loads(FsPath(f).read_text(encoding="utf-8"))
        records.extend(payload["records"] if isinstance(payload, dict) else payload)
    return records


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description="Fit/evaluate the isotonic calibration layer")
    ap.add_argument("--train", nargs="+", required=True, help="forecasts.json files (training seeds)")
    ap.add_argument("--test", nargs="+", required=True, help="forecasts.json files (HELD-OUT seeds)")
    ap.add_argument("--save", default="runs/isotonic.json")
    args = ap.parse_args(argv)

    train, test = _load_records(args.train), _load_records(args.test)
    cal = IsotonicCalibrator.fit(train)
    cal.save(args.save)
    m_train = evaluate(train, cal)
    m_test = evaluate(test, cal)
    print(f"trained on {m_train['n']} forecasts -> {args.save}")
    print(f"{'':<12}{'cal_err raw':>13}{'cal_err iso':>13}{'brier raw':>11}{'brier iso':>11}{'oracle':>9}")
    for name, m in (("train", m_train), ("HELD-OUT", m_test)):
        print(f"{name:<12}{m['raw_cal_err']:>13.4f}{m['iso_cal_err']:>13.4f}"
              f"{m['raw_brier']:>11.4f}{m['iso_brier']:>11.4f}{m['oracle_brier']:>9.4f}")
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
