import { useEffect, useMemo, useState } from "react";
import { get, post, fmt4, fmtPct } from "../api";
import {
  BASELINE_NAMES, ExplainPanel, LeaderTable, PALETTE, RegimeBars, ReliabilityChart,
} from "../components";

// Results — built for someone who has never seen this project. The backend
// computes every number and every verdict sentence; this screen lays them out.

export default function Results({ focusTag }: { focusTag: string | null }) {
  const [runs, setRuns] = useState<any[]>([]);
  const [tag, setTag] = useState<string | null>(focusTag);
  const [mode, setMode] = useState<"run" | "all">(focusTag ? "run" : "all");
  const [data, setData] = useState<any>(null);       // run results payload
  const [board, setBoard] = useState<any>(null);     // cross-run leaderboard
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [picked, setPicked] = useState<Set<string>>(new Set()); // "tag||label"
  const [cmp, setCmp] = useState<any>(null);
  const [cmpLoading, setCmpLoading] = useState(false);

  useEffect(() => {
    get("/api/runs").then((d) => {
      setRuns(d.runs);
      if (!tag) {
        const first = d.runs.find((r: any) => r.done > 0);
        if (first) setTag(first.tag);
      }
    });
  }, []);

  useEffect(() => { if (focusTag) { setTag(focusTag); setMode("run"); } }, [focusTag]);

  useEffect(() => {
    if (mode === "all") {
      setLoading(true); setError("");
      get("/api/leaderboard").then(setBoard).catch((e) => setError(String(e.message || e)))
        .finally(() => setLoading(false));
    } else if (tag) {
      setLoading(true); setError(""); setData(null);
      get(`/api/runs/${tag}/results`).then(setData).catch((e) => setError(String(e.message || e)))
        .finally(() => setLoading(false));
    }
  }, [mode, tag]);

  const togglePick = (key: string) => {
    const next = new Set(picked);
    next.has(key) ? next.delete(key) : next.add(key);
    setPicked(next);
    setCmp(null);
  };

  const runCompare = async () => {
    setCmpLoading(true); setError("");
    try {
      const arms = [...picked].map((k) => {
        const [t, label] = k.split("||");
        return { tag: t, label };
      });
      setCmp(await post("/api/compare", { arms }));
    } catch (e: any) {
      setError(String(e.message || e));
    } finally {
      setCmpLoading(false);
    }
  };

  const lesson = data?.lesson || board?.lesson;
  const ex = data?.explainers || board?.explainers || {};

  return (
    <div>
      <div className="card spread">
        <div style={{ display: "flex", gap: 12, alignItems: "center", flexWrap: "wrap" }}>
          <h2 style={{ margin: 0 }}>Results</h2>
          <select value={mode === "all" ? "__all__" : tag || ""} onChange={(e) => {
            const v = e.target.value;
            if (v === "__all__") setMode("all");
            else { setTag(v); setMode("run"); }
          }}>
            <option value="__all__">All runs — leaderboard</option>
            {runs.map((r) => (
              <option key={r.tag} value={r.tag} disabled={!r.done}>
                {r.name} ({r.state}, {r.done}/{r.total})
              </option>
            ))}
          </select>
        </div>
        <div style={{ display: "flex", gap: 8, alignItems: "center" }}>
          <span className="muted small">{picked.size} arm{picked.size === 1 ? "" : "s"} picked for compare</span>
          <button className="primary" disabled={picked.size < 2 || cmpLoading} onClick={runCompare}>
            {cmpLoading ? "Comparing…" : "Compare picked arms"}
          </button>
        </div>
      </div>

      {lesson && (
        <details open={mode === "run" || mode === "all"} className="lesson">
          <summary><b>{lesson.title}</b> <span className="muted small">(start here)</span></summary>
          <p style={{ marginBottom: 0 }}>{lesson.body}</p>
        </details>
      )}

      {error && <div className="card"><span className="fail">{error}</span></div>}
      {loading && <div className="card muted">Computing… (first view after a server restart can take a minute while the FittedHMM baseline loads)</div>}

      {cmp && <CompareView cmp={cmp} ex={ex} onClose={() => setCmp(null)} />}

      {!cmp && mode === "all" && board && (
        <AllRuns board={board} picked={picked} togglePick={togglePick} ex={ex} />
      )}
      {!cmp && mode === "run" && data && (
        <RunView data={data} picked={picked} togglePick={togglePick} />
      )}
    </div>
  );
}

function AllRuns({ board, picked, togglePick, ex }: any) {
  const rows = board.rows.map((r: any) => ({
    key: `${r.tag}||${r.arm}`,
    label: r.arm,
    sub: `${r.run} (${r.world})`,
    m: r,
  }));
  return (
    <>
      <div className="card">
        <h2>Leaderboard — every arm from every run</h2>
        {board.mixed_worlds && (
          <p className="small" style={{ color: "var(--warn)" }}>
            Mixed worlds in this table — v1 and v2 numbers are not directly comparable.
          </p>
        )}
        <p className="muted small">
          Baseline rows are pooled over the runs shown (weighted by forecast count). Tick arms
          (2+) and hit Compare — comparing two arms from the SAME run is paired on identical
          steps, the cleanest possible test.
        </p>
        <LeaderTable rows={rows} baselines={board.baselines} onPick={togglePick} picked={picked} />
        <div className="explaingrid">
          <ExplainPanel ex={ex.cal_err} />
          <ExplainPanel ex={ex.capture} />
          <ExplainPanel ex={ex.baselines} />
        </div>
      </div>
    </>
  );
}

function RunView({ data, picked, togglePick }: any) {
  const ex = data.explainers || {};
  const armEntries: [string, any][] = Object.entries(data.arms);
  const [armSel, setArmSel] = useState<string | null>(armEntries[0]?.[0] || null);
  useEffect(() => {
    if (armEntries.length && (!armSel || !data.arms[armSel])) setArmSel(armEntries[0][0]);
  }, [data]);

  const rows = armEntries
    .sort((a, b) => a[1].metrics.cal_err - b[1].metrics.cal_err)
    .map(([label, a]) => ({
      key: `${data.tag}||${label}`,
      label,
      sub: a.n_errors ? `${a.n_errors} call errors excluded` : undefined,
      m: { ...a.metrics, brier: a.brier },
    }));

  const arm = armSel ? data.arms[armSel] : null;
  const series = arm ? [{ label: armSel, bins: arm.reliability, color: PALETTE[0] }] : [];

  return (
    <>
      <div className="card">
        <h2>{data.name} <span className="chip world">world {data.world}</span> <span className={`chip ${data.state}`}>{data.state}</span></h2>
        <p style={{ fontSize: 14.5 }}>{data.paragraph}</p>
      </div>

      <div className="card">
        <h2>Arms vs the ladder</h2>
        <LeaderTable rows={rows} baselines={data.baselines} onPick={togglePick} picked={picked} />
        <div className="explaingrid">
          <ExplainPanel ex={ex.cal_err} verdict={arm?.verdicts.calibration} />
          <ExplainPanel ex={ex.overconf} verdict={arm?.verdicts.overconfidence} warn />
          <ExplainPanel ex={ex.capture} verdict={arm?.verdicts.capture} />
          <ExplainPanel ex={ex.baselines} />
        </div>
      </div>

      <div className="card">
        <div className="spread">
          <h2>Reliability curve</h2>
          <select value={armSel || ""} onChange={(e) => setArmSel(e.target.value)}>
            {armEntries.map(([label]) => <option key={label} value={label}>{label}</option>)}
          </select>
        </div>
        <ReliabilityChart series={series} showPTrue />
        <div className="explaingrid">
          <ExplainPanel ex={ex.reliability} verdict={arm?.verdicts.overconfidence} />
          <ExplainPanel ex={ex.brier} verdict={arm?.verdicts.brier_contrast} warn />
        </div>
      </div>

      <div className="card">
        <h2>Regime breakdown {armSel && <span className="muted small">— {armSel}</span>}</h2>
        {arm && (
          <>
            <RegimeBars arms={[{ label: armSel!, per_regime: arm.per_regime }]} />
            <table>
              <thead>
                <tr><th>true regime</th><th className="num">n</th><th className="num">avg stated P(up)</th>
                  <th className="num">avg true P(up)</th><th className="num">avg confidence</th>
                  <th className="num">cal err</th><th>character</th></tr>
              </thead>
              <tbody>
                {arm.per_regime.map((r: any) => (
                  <tr key={r.regime}>
                    <td>{r.regime}</td><td className="num">{r.n}</td>
                    <td className="num">{r.n ? fmt4(r.avg_model_prob) : "–"}</td>
                    <td className="num">{r.n ? fmt4(r.avg_p_true) : "–"}</td>
                    <td className="num">{r.n ? fmt4(r.avg_confidence) : "–"}</td>
                    <td className="num">{r.n ? fmt4(r.avg_cal_err) : "–"}</td>
                    <td className="muted small">{r.note}</td>
                  </tr>
                ))}
              </tbody>
            </table>
            <ExplainPanel ex={ex.regime_slice} verdict={arm.verdicts.conviction_shift} warn />
          </>
        )}
      </div>

      {arm?.regime_belief?.n_claims > 0 && (
        <div className="card">
          <h2>Did it know where it was? <span className="muted small">— {armSel}</span></h2>
          <p className="muted small">
            Each forecast also stated a tape-character label (e.g. “steady_uptrend”). Graded
            against the TRUE hidden regime: exact accuracy {fmtPct(arm.regime_belief.exact_accuracy)},
            calm-vs-turbulent agreement {fmtPct(arm.regime_belief.calm_turb_accuracy)} over {arm.regime_belief.n_claims} claims.
          </p>
          <table>
            <thead><tr><th>weeks since the regime flipped</th><th className="num">n</th><th className="num">label accuracy</th></tr></thead>
            <tbody>
              {Object.entries(arm.regime_belief.detection_lag || {}).map(([k, v]: any) => (
                <tr key={k}><td>{k}</td><td className="num">{v.n}</td>
                  <td className="num">{v.n ? fmtPct(v.accuracy) : "–"}</td></tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </>
  );
}

function CompareView({ cmp, ex, onClose }: any) {
  const series = cmp.arms.map((a: any, i: number) => ({
    label: `${a.label}`, bins: a.reliability, color: PALETTE[i % PALETTE.length],
  }));
  const d4 = (x: number) => (x > 0 ? `+${x.toFixed(4)}` : x.toFixed(4));
  const dPct = (x: number) => (x > 0 ? `+${(100 * x).toFixed(0)}%` : `${(100 * x).toFixed(0)}%`);
  return (
    <>
      <div className="card">
        <div className="spread">
          <h2>Side-by-side {cmp.paired ? "— PAIRED (identical steps)" : "— unpaired (different runs)"}</h2>
          <button onClick={onClose}>← back</button>
        </div>
        <table>
          <thead>
            <tr><th>metric</th>{cmp.arms.map((a: any, i: number) => (
              <th key={i} className="num" style={{ color: PALETTE[i % PALETTE.length] }}>{a.label}<br />
                <span className="muted small">{a.tag}</span></th>))}
            </tr>
          </thead>
          <tbody>
            {[
              ["n forecasts", (a: any) => a.metrics.n],
              ["cal err vs p_true", (a: any) => fmt4(a.metrics.cal_err)],
              ["overconfident", (a: any) => fmtPct(a.metrics.overconf)],
              ["signal capture", (a: any) => fmtPct(a.metrics.capture)],
              ["Brier (vs outcomes)", (a: any) => fmt4(a.brier)],
            ].map(([label, fn]: any) => (
              <tr key={label}><td>{label}</td>
                {cmp.arms.map((a: any, i: number) => <td key={i} className="num">{fn(a)}</td>)}</tr>
            ))}
          </tbody>
        </table>
        {cmp.deltas.length > 0 && (
          <>
            <h3 style={{ marginTop: 14 }}>Deltas vs “{cmp.arms[0].label}”</h3>
            <table>
              <thead><tr><th>arm</th><th className="num">Δ cal err</th><th className="num">Δ capture</th><th className="num">Δ overconf</th></tr></thead>
              <tbody>
                {cmp.deltas.map((d: any) => (
                  <tr key={d.label}>
                    <td>{d.label}</td>
                    <td className={`num ${d.delta_cal_err < 0 ? "delta-good" : "delta-bad"}`}>{d4(d.delta_cal_err)}</td>
                    <td className={`num ${d.delta_capture > 0 ? "delta-good" : "delta-bad"}`}>{dPct(d.delta_capture)}</td>
                    <td className={`num ${d.delta_overconf < 0 ? "delta-good" : "delta-bad"}`}>{dPct(d.delta_overconf)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
            <p className="muted small">Green = better (lower error / more capture / less overconfidence).</p>
          </>
        )}
        {cmp.per_seed_deltas?.length > 0 && (
          <>
            <h3 style={{ marginTop: 14 }}>Per-seed sign test <span className="muted small">(“{cmp.arms[0].label}” minus “{cmp.arms[1].label}”; positive = second arm better)</span></h3>
            <table>
              <thead><tr><th>seed</th><th className="num">Δ cal err</th></tr></thead>
              <tbody>
                {cmp.per_seed_deltas.map((d: any) => (
                  <tr key={d.seed}><td>{d.seed}</td>
                    <td className={`num ${d.delta_cal_err > 0 ? "delta-good" : "delta-bad"}`}>{d4(d.delta_cal_err)}</td></tr>
                ))}
              </tbody>
            </table>
          </>
        )}
      </div>
      <div className="card">
        <h2>Overlaid reliability curves</h2>
        <ReliabilityChart series={series} />
        <ExplainPanel ex={ex.reliability} />
      </div>
      <div className="card">
        <h2>Calibration error by true regime</h2>
        <RegimeBars arms={cmp.arms.map((a: any, i: number) => ({
          label: a.label, per_regime: a.per_regime, color: PALETTE[i % PALETTE.length],
        }))} />
        <ExplainPanel ex={ex.regime_slice} />
      </div>
      <div className="card">
        <h2>What each arm's numbers say</h2>
        {cmp.arms.map((a: any, i: number) => (
          <div key={i} className="explain" style={{ borderLeftColor: PALETTE[i % PALETTE.length] }}>
            <div className="title">{a.label}</div>
            <div>{a.verdicts.calibration}</div>
            <div>{a.verdicts.overconfidence}</div>
            <div>{a.verdicts.capture}</div>
            {a.verdicts.conviction_shift && <div>{a.verdicts.conviction_shift}</div>}
          </div>
        ))}
      </div>
    </>
  );
}
