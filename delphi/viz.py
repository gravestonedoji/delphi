"""Visualization (Delphi extra) — see the hidden world the forecaster can't.

Renders a path as a PNG with three stacked, x-aligned panels:

  1. Price (log scale), background shaded by the HIDDEN regime, with jump days
     marked. Rug-pulls (euphoria -> crash with no warning) are annotated.
  2. The answer key: p_true(next up) over time, against the 0.50 line.
  3. (optional) Model forecasts overlaid on p_true, so you can literally see the
     gap between what the model believed and what was true.

The whole point of Delphi is that panel 1's colors and panel 2's truth are
invisible to the forecaster; it sees only the gray price line.
"""

from __future__ import annotations

import json
from pathlib import Path as FsPath
from typing import List, Optional

import matplotlib
matplotlib.use("Agg")  # headless / file output
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

from .config import Config, DEFAULT_CONFIG
from .generator import Path

# Stable color per regime name (extra names fall back to a cycle).
_REGIME_COLORS = {
    "euphoria":   "#1b7837",  # deep green
    "bull":       "#7fbf7b",  # light green
    "chop":       "#d9d9d9",  # gray
    "bear":       "#fdae61",  # orange (the 2022-style grind)
    "correction": "#fdae61",  # orange (legacy alias)
    "crash":      "#d73027",  # red
    # legacy world
    "calm_up":    "#7fbf7b",
    "calm_down":  "#fdae61",
    "high_vol":   "#d73027",
}
_FALLBACK_CYCLE = ["#4575b4", "#91bfdb", "#d9d9d9", "#fc8d59", "#d73027"]


def _color_for(name: str, idx: int) -> str:
    return _REGIME_COLORS.get(name, _FALLBACK_CYCLE[idx % len(_FALLBACK_CYCLE)])


def _regime_segments(regime_idx: np.ndarray):
    """Yield (start, end, regime_index) for each contiguous regime run, so we
    shade a handful of spans instead of thousands."""
    if len(regime_idx) == 0:
        return
    start = 0
    cur = regime_idx[0]
    for i in range(1, len(regime_idx)):
        if regime_idx[i] != cur:
            yield start, i, int(cur)
            start, cur = i, regime_idx[i]
    yield start, len(regime_idx), int(cur)


def plot_path(
    path: Path,
    cfg: Config = DEFAULT_CONFIG,
    *,
    out: str = "runs/world.png",
    start: int = 0,
    length: Optional[int] = None,
    forecast_records: Optional[List[dict]] = None,
    title: Optional[str] = None,
) -> str:
    bars = path.bars
    end = len(bars) if length is None else min(len(bars), start + length)
    sl = slice(start, end)

    steps = np.array([b.step for b in bars[sl]])
    close = np.array([b.close for b in bars[sl]])
    ridx = np.array([b.regime_index for b in bars[sl]])
    rname = [b.regime_name for b in bars[sl]]
    jumped = np.array([b.jumped for b in bars[sl]])
    p_true = np.array([b.p_true_next for b in bars[sl]])

    has_fc = bool(forecast_records)
    nrows = 3 if has_fc else 2
    heights = [3, 1.4, 1.4] if has_fc else [3, 1.6]
    fig, axes = plt.subplots(
        nrows, 1, figsize=(15, 8 if has_fc else 6.5),
        sharex=True, gridspec_kw={"height_ratios": heights},
    )
    ax_price = axes[0]
    ax_ptrue = axes[1]
    ax_fc = axes[2] if has_fc else None

    # --- panel 1: price + regime shading + jumps --------------------------
    for s, e, ri in _regime_segments(ridx):
        ax_price.axvspan(steps[s], steps[min(e, len(steps) - 1)],
                         color=_color_for(cfg.regimes[ri].name, ri), alpha=0.35, lw=0)
    ax_price.plot(steps, close, color="#222222", lw=0.9, label="Close (what the model sees)")
    jx = steps[jumped]
    jy = close[jumped]
    if len(jx):
        ax_price.scatter(jx, jy, marker="v", color="black", s=22, zorder=5,
                         label=f"jump day ({len(jx)})")
    ax_price.set_yscale("log")
    ax_price.set_ylabel("Price (log)")
    ax_price.set_title(title or f"Delphi world — {cfg.model}  ({end - start} of {len(bars)} bars)")

    # annotate rug-pulls: euphoria/bull immediately into crash
    crash_i = next((i for i, r in enumerate(cfg.regimes) if r.name == "crash"), None)
    safe_i = {i for i, r in enumerate(cfg.regimes) if r.name in ("euphoria", "bull")}
    if crash_i is not None:
        flips = np.where((ridx[1:] == crash_i) & np.isin(ridx[:-1], list(safe_i)))[0] + 1
        for f in flips[:8]:  # cap annotations to keep it readable
            ax_price.annotate("rug-pull", xy=(steps[f], close[f]),
                              xytext=(steps[f], close[f] * 1.35), fontsize=8, color="#d73027",
                              ha="center", arrowprops=dict(arrowstyle="->", color="#d73027", lw=1.2))

    # regime legend
    seen = []
    handles = []
    for i, r in enumerate(cfg.regimes):
        if r.name not in seen:
            seen.append(r.name)
            handles.append(Patch(facecolor=_color_for(r.name, i), alpha=0.5,
                                  label=f"{r.name} (p={path_p_true(cfg, i):.2f})"))
    leg1 = ax_price.legend(handles=handles, loc="upper left", fontsize=8, ncol=len(handles),
                           title="hidden regime")
    ax_price.add_artist(leg1)
    ax_price.legend(loc="lower right", fontsize=8)

    # --- panel 2: the answer key ------------------------------------------
    ax_ptrue.plot(steps, p_true, color="#2166ac", lw=1.0)
    ax_ptrue.axhline(0.5, color="gray", ls="--", lw=0.8)
    ax_ptrue.fill_between(steps, 0.5, p_true, where=p_true >= 0.5, color="#1b7837", alpha=0.25)
    ax_ptrue.fill_between(steps, 0.5, p_true, where=p_true < 0.5, color="#d73027", alpha=0.25)
    ax_ptrue.set_ylabel("p_true\n(next up)")
    ax_ptrue.set_ylim(min(0.3, p_true.min() - 0.03), max(0.7, p_true.max() + 0.03))

    # --- panel 3: model vs truth ------------------------------------------
    if has_fc:
        fr = [r for r in forecast_records if start <= r["step"] < end]
        fs = np.array([r["step"] for r in fr])
        fp = np.array([r["model_prob"] for r in fr])
        ft = np.array([r["p_true"] for r in fr])
        ax_fc.axhline(0.5, color="gray", ls="--", lw=0.8)
        ax_fc.plot(fs, ft, color="#2166ac", lw=1.0, label="p_true (truth)", zorder=2)
        ax_fc.scatter(fs, fp, color="#d73027", s=14, label="model forecast", zorder=3)
        ax_fc.vlines(fs, np.minimum(fp, ft), np.maximum(fp, ft),
                     color="#d73027", alpha=0.4, lw=0.8, zorder=1)
        ax_fc.set_ylabel("model\nvs truth")
        ax_fc.legend(loc="upper left", fontsize=8, ncol=2)
        ax_fc.set_ylim(0.0, 1.0)

    axes[-1].set_xlabel("Step (week)")
    fig.tight_layout()
    out_path = FsPath(out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    return str(out_path)


def path_p_true(cfg: Config, regime_index: int) -> float:
    from .answer_key import p_true_for_regime
    return p_true_for_regime(regime_index, cfg)


def load_forecast_records(forecasts_json: str) -> List[dict]:
    payload = json.loads(FsPath(forecasts_json).read_text(encoding="utf-8"))
    return payload["records"] if isinstance(payload, dict) else payload
