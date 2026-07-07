"""Live showdown dashboard — run in its own terminal (or double-click dashboard.bat).

    python dashboard.py            # refresh every 3s until Ctrl-C
    python dashboard.py --once     # print one snapshot and exit

Reads runs/showdown_status.json + the unit checkpoints. Shows per-unit progress
bars, an overall bar, a RUNNING / STALLED / DEAD / DONE state (PID + file-activity
based), and a live leaderboard computed from whatever forecasts exist so far.
If the run died, it tells you — and the fix is always: rerun showdown.bat
(the runner resumes from checkpoints, nothing is ever lost).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path as FsPath

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

RUNS = FsPath("runs")
STATUS = RUNS / "showdown_status.json"
STALL_AFTER = 120  # seconds without any file activity while incomplete


def pid_alive(pid: int) -> bool:
    try:
        out = subprocess.run(
            ["tasklist", "/FI", f"PID eq {pid}", "/NH"],
            capture_output=True, text=True, timeout=10,
        ).stdout
        return str(pid) in out
    except Exception:
        return False


def count_lines(path: str) -> int:
    p = FsPath(path)
    if not p.exists():
        return 0
    with open(p, "rb") as fh:
        return sum(1 for _ in fh)


def bar(done: int, total: int, width: int = 26) -> str:
    total = max(total, 1)
    fill = round(width * min(done, total) / total)
    return "[" + "#" * fill + "-" * (width - fill) + "]"


def leaderboard(units: list[dict]) -> list[dict]:
    by_model: dict[str, list] = {}
    for u in units:
        p = FsPath(u["checkpoint"])
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not r.get("error"):
                by_model.setdefault(u["model"], []).append(r)
    rows = []
    for m, recs in by_model.items():
        n = len(recs)
        ce = sum(abs(r["model_prob"] - r["p_true"]) for r in recs) / n
        coin = sum(abs(0.5 - r["p_true"]) for r in recs) / n
        try:
            bce = sum(abs(r["baselines"]["bayes_filter"] - r["p_true"]) for r in recs) / n
        except KeyError:
            bce = float("nan")
        cap = (coin - ce) / max(coin - bce, 1e-9) if bce == bce else float("nan")
        rows.append({"model": m, "n": n, "cal_err": ce, "capture": cap})
    rows.sort(key=lambda r: r["cal_err"])
    return rows


def render() -> str:
    if not STATUS.exists():
        return (f"no run found ({STATUS}).\n\nStart one with its .bat "
                "(showdown.bat / haiku_stack.bat / dial.bat / anchor.bat)\n")

    st = json.loads(STATUS.read_text(encoding="utf-8"))
    units = st.get("units", [])
    # live progress = current checkpoint line counts
    for u in units:
        u["live_done"] = count_lines(u["checkpoint"])

    total = sum(u["expected"] for u in units)
    done = sum(min(u["live_done"], u["expected"]) for u in units)

    # activity = newest mtime among status + checkpoints
    mtimes = [STATUS.stat().st_mtime] + [
        FsPath(u["checkpoint"]).stat().st_mtime
        for u in units if FsPath(u["checkpoint"]).exists()
    ]
    idle = time.time() - max(mtimes)
    finished = done >= total or st.get("finished_at")
    alive = pid_alive(int(st.get("pid", -1)))

    summary = STATUS.name.replace("_status.json", "_summary.json")
    if finished:
        state, hint = "DONE", f"full results: runs/{summary}"
    elif alive and idle < STALL_AFTER:
        state, hint = "RUNNING", ""
    elif alive:
        state, hint = "STALLED", f"no activity for {int(idle)}s (long call/retry, or wedged)"
    else:
        state, hint = "DEAD", "process gone - rerun its .bat to RESUME (nothing lost)"

    L = []
    L.append("=" * 74)
    name = STATUS.name.replace("_status.json", "").upper()
    L.append(f" DELPHI {name}   state: {state}" + (f"   ({hint})" if hint else ""))
    L.append(f" overall {bar(done, total, 40)} {done}/{total}   "
             f"last activity {int(idle)}s ago")
    L.append("=" * 74)
    cur = st.get("current") or {}
    for u in units:
        d = min(u["live_done"], u["expected"])
        mark = " <- now" if (cur.get("model") == u["model"] and cur.get("seed") == u["seed"]) else ""
        err = "  ERR: " + u["error"][:40] if u.get("error") else ""
        name = u["model"].split("/", 1)[-1][:30]
        L.append(f" {name:<32} s{u['seed']} {bar(d, u['expected'])} {d:>4}/{u['expected']}{mark}{err}")
    L.append("-" * 74)
    L.append(" LIVE LEADERBOARD (so far; lower cal_err = better, capture vs Bayes ceiling)")
    rows = leaderboard(units)
    if rows:
        L.append(f" {'model':<36}{'n':>6}{'cal_err':>10}{'capture':>10}")
        for r in rows:
            cap = f"{r['capture']:.0%}" if r["capture"] == r["capture"] else "n/a"
            L.append(f" {r['model'].split('/', 1)[-1][:34]:<36}{r['n']:>6}{r['cal_err']:>10.4f}{cap:>10}")
    else:
        L.append(" (no forecasts yet)")
    L.append("-" * 74)
    L.append(time.strftime(" %H:%M:%S") + "  refresh 3s, Ctrl-C to quit. Runner is "
             "independent: closing this dashboard changes nothing.")
    return "\n".join(L) + "\n"


def main() -> int:
    global STATUS
    ap = argparse.ArgumentParser()
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--status", default=str(STATUS),
                    help="status file to watch (default: the showdown; runners "
                         "write runs/<tag>_status.json)")
    args = ap.parse_args()
    STATUS = FsPath(args.status)
    if args.once:
        print(render())
        return 0
    try:
        while True:
            os.system("cls" if os.name == "nt" else "clear")
            print(render())
            time.sleep(3)
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    sys.exit(main())
