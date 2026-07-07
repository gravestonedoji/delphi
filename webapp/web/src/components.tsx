import {
  CartesianGrid, Legend, Line, LineChart, ResponsiveContainer,
  Tooltip, XAxis, YAxis, BarChart, Bar,
} from "recharts";
import { fmt4, fmtPct } from "./api";

// Observable-10 categorical palette minus the dark-hostile green/brown,
// reordered so confusable hues are non-adjacent (per Observable's own
// deuteranopia testing). Gray is RESERVED for baseline/reference series.
export const PALETTE = ["#4269d0", "#efb118", "#ff725c", "#6cc5b0", "#a463f2", "#ff8ab7", "#97bbf5"];
export const BASELINE_GRAY = "#9498a0";

export const BASELINE_NAMES: Record<string, string> = {
  coin_flip: "Coin (always 50%)",
  drift: "Drift (long-run trend)",
  naive_momentum: "Momentum (naive)",
  fitted_hmm: "FittedHMM (free quant)",
  bayes_filter: "Bayes ceiling (OracleFilter)",
  consensus: "Synthetic crowd",
};
// the order the ladder always shows
export const BASELINE_ORDER = ["coin_flip", "drift", "naive_momentum", "consensus", "fitted_hmm", "bayes_filter"];
const BADGE: Record<string, string> = { bayes_filter: "CEILING", fitted_hmm: "QUANT" };

const TOOLTIP_STYLE = {
  background: "#16181d",
  border: "1px solid rgba(255,255,255,0.10)",
  borderRadius: 8,
  boxShadow: "0 8px 24px rgba(0,0,0,0.5)",
  fontSize: 12,
  padding: "8px 12px",
} as const;
const AXIS_TICK = { fontSize: 11, fill: "#6b7080" } as const;

export function ExplainPanel({ ex, verdict, warn }: { ex: any; verdict?: string; warn?: boolean }) {
  if (!ex) return null;
  return (
    <div className="explain">
      <div className="title">{ex.name}</div>
      <div>{ex.what}</div>
      <div className="gb">{ex.good_bad}</div>
      {verdict && <div className={`verdict ${warn ? "warn" : ""}`}>▸ {verdict}</div>}
    </div>
  );
}

/** Leaderboard table: arm rows + the always-shown baseline ladder. */
export function LeaderTable({ rows, baselines, onPick, picked }: {
  rows: { key: string; label: string; sub?: string; m: any }[];
  baselines: Record<string, any>;
  onPick?: (key: string) => void;
  picked?: Set<string>;
}) {
  const base = BASELINE_ORDER.filter((b) => baselines[b]).map((b) => ({ b, m: baselines[b] }));
  // best-arm highlights (arms only — baselines are references, not contestants)
  const bestCal = rows.length > 1 ? Math.min(...rows.map((r) => r.m.cal_err)) : null;
  const bestCap = rows.length > 1 ? Math.max(...rows.map((r) => r.m.capture)) : null;
  return (
    <table className="data">
      <thead>
        <tr>
          {onPick && <th className="pick" />}
          <th>arm</th><th className="num">n</th>
          <th className="num">cal err vs p_true</th>
          <th className="num">overconfident</th>
          <th className="num">signal capture</th>
          <th className="num">Brier</th>
        </tr>
      </thead>
      <tbody>
        {rows.map((r) => (
          <tr key={r.key} className={picked?.has(r.key) ? "hl" : ""}>
            {onPick && (
              <td className="pick"><input type="checkbox" checked={picked?.has(r.key) || false}
                onChange={() => onPick(r.key)} /></td>
            )}
            <td>{r.label}{r.sub && <span className="muted small"> · {r.sub}</span>}</td>
            <td className="num dim">{r.m.n}</td>
            <td className={`num ${r.m.cal_err === bestCal ? "best" : ""}`}>{fmt4(r.m.cal_err)}</td>
            <td className="num">{fmtPct(r.m.overconf)}</td>
            <td className={`num ${r.m.capture === bestCap ? "best" : ""}`}>{fmtPct(r.m.capture)}</td>
            <td className="num">{r.m.brier !== undefined ? fmt4(r.m.brier) : "–"}</td>
          </tr>
        ))}
        {base.map(({ b, m }) => (
          <tr key={b} className="reference">
            {onPick && <td className="pick" />}
            <td>{BASELINE_NAMES[b] || b}<span className="refbadge">{BADGE[b] || "BASELINE"}</span></td>
            <td className="num dim">{m.n}</td>
            <td className="num">{fmt4(m.cal_err)}</td>
            <td className="num">{fmtPct(m.overconf)}</td>
            <td className="num">{fmtPct(m.capture)}</td>
            <td className="num">{m.brier !== undefined ? fmt4(m.brier) : "–"}</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

/** Reliability curves with the perfect-calibration diagonal.
 *  series: [{label, color, bins: [{mean_pred, realized_freq, mean_p_true, n}]}] */
export function ReliabilityChart({ series, showPTrue }: { series: any[]; showPTrue?: boolean }) {
  return (
    <ResponsiveContainer width="100%" height={340}>
      <LineChart margin={{ top: 10, right: 20, bottom: 10, left: 0 }}>
        <CartesianGrid stroke="rgba(255,255,255,0.06)" vertical={false} />
        <XAxis type="number" dataKey="x" domain={[0, 1]} tickCount={11}
          axisLine={false} tickLine={false} tick={AXIS_TICK} tickMargin={8}
          label={{ value: "stated probability", position: "insideBottom", offset: -5, fill: "#6b7080", fontSize: 11 }} />
        <YAxis type="number" domain={[0, 1]} tickCount={11}
          axisLine={false} tickLine={false} tick={AXIS_TICK} tickMargin={8} />
        <Tooltip
          contentStyle={TOOLTIP_STYLE}
          labelStyle={{ color: "#a1a1aa", fontSize: 11 }}
          cursor={{ stroke: "rgba(255,255,255,0.15)" }}
          formatter={(v: any) => (typeof v === "number" ? v.toFixed(3) : v)}
          labelFormatter={(v: any) => `stated ≈ ${Number(v).toFixed(2)}`} />
        <Legend verticalAlign="top" align="right" iconType="plainline"
          wrapperStyle={{ fontSize: 11, paddingBottom: 8 }} />
        <Line name="perfect calibration" data={[{ x: 0, y: 0 }, { x: 1, y: 1 }]}
          dataKey="y" stroke="rgba(255,255,255,0.25)" strokeDasharray="4 4"
          strokeWidth={1} dot={false} isAnimationActive={false} />
        {series.map((s, i) => (
          <Line key={s.label} name={s.label}
            data={s.bins.map((b: any) => ({ x: b.mean_pred, y: b.realized_freq, n: b.n }))}
            dataKey="y" stroke={s.color || PALETTE[i % PALETTE.length]}
            strokeWidth={2} dot={false}
            activeDot={{ r: 4, strokeWidth: 2, stroke: "#0a0a0b" }}
            isAnimationActive={false} />
        ))}
        {showPTrue && series.map((s, i) => (
          <Line key={s.label + "-pt"} name={`${s.label} — true odds`}
            data={s.bins.map((b: any) => ({ x: b.mean_pred, y: b.mean_p_true }))}
            dataKey="y" stroke={BASELINE_GRAY}
            strokeDasharray="3 5" strokeWidth={1.5} dot={false} isAnimationActive={false} />
        ))}
      </LineChart>
    </ResponsiveContainer>
  );
}

/** Calibration error by true hidden regime, one bar group per regime. */
export function RegimeBars({ arms }: { arms: { label: string; color?: string; per_regime: any[] }[] }) {
  const regimes = ["euphoria", "bull", "chop", "bear", "crash"];
  const data = regimes.map((rg) => {
    const row: any = { regime: rg };
    arms.forEach((a) => {
      const hit = a.per_regime.find((x: any) => x.regime === rg);
      row[a.label] = hit && hit.n ? +(hit.avg_cal_err ?? 0).toFixed(4) : null;
    });
    return row;
  });
  return (
    <ResponsiveContainer width="100%" height={260}>
      <BarChart data={data} margin={{ top: 10, right: 20, bottom: 5, left: 0 }} barCategoryGap="25%">
        <CartesianGrid stroke="rgba(255,255,255,0.06)" vertical={false} />
        <XAxis dataKey="regime" axisLine={false} tickLine={false} tick={AXIS_TICK} tickMargin={8} />
        <YAxis axisLine={false} tickLine={false} tick={AXIS_TICK} tickMargin={8} />
        <Tooltip contentStyle={TOOLTIP_STYLE} labelStyle={{ color: "#a1a1aa", fontSize: 11 }}
          cursor={{ fill: "rgba(255,255,255,0.04)" }} />
        <Legend verticalAlign="top" align="right" wrapperStyle={{ fontSize: 11, paddingBottom: 8 }} />
        {arms.map((a, i) => (
          <Bar key={a.label} dataKey={a.label} maxBarSize={36} radius={[3, 3, 0, 0]}
            fill={a.color || PALETTE[i % PALETTE.length]} isAnimationActive={false} />
        ))}
      </BarChart>
    </ResponsiveContainer>
  );
}
