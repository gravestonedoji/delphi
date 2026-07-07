import { useEffect, useState } from "react";
import { get, post } from "../api";

// Live run monitor — a web rendering of dashboard.py: same status files, same
// RUNNING / STALLED / DEAD / DONE logic (computed server-side). Read-only
// except the Resume button, which re-spawns the detached runner (top-up).

const Bar = ({ done, total, big, active, errors = 0 }: {
  done: number; total: number; big?: boolean; active?: boolean; errors?: number;
}) => {
  // failed calls render as a red segment — a fully-failed run must not look green
  const good = Math.max(0, Math.min(done, total) - errors);
  const pct = (n: number) => (total ? (100 * n) / total : 0);
  return (
    <div className={`bar ${big ? "big" : ""} ${active ? "active" : ""}`}>
      <div style={{ width: `${pct(good)}%` }} />
      {errors > 0 && <div className="err" style={{ width: `${pct(Math.min(errors, total))}%` }} />}
    </div>
  );
};

const ago = (t?: number) => {
  if (!t) return "–";
  const s = Math.max(0, Date.now() / 1000 - t);
  if (s < 90) return `${Math.round(s)}s ago`;
  if (s < 5400) return `${Math.round(s / 60)}m ago`;
  return `${(s / 3600).toFixed(1)}h ago`;
};

export default function Monitor({ focusTag, onViewResults }: {
  focusTag: string | null;
  onViewResults: (tag: string) => void;
}) {
  const [runs, setRuns] = useState<any[]>([]);
  const [sel, setSel] = useState<string | null>(focusTag);
  const [detail, setDetail] = useState<any>(null);
  const [log, setLog] = useState("");
  const [showLog, setShowLog] = useState(false);
  const [resuming, setResuming] = useState(false);
  const [retrying, setRetrying] = useState(false);

  useEffect(() => { if (focusTag) setSel(focusTag); }, [focusTag]);

  useEffect(() => {
    let live = true;
    const tick = () => get("/api/runs").then((d) => {
      if (!live) return;
      setRuns(d.runs);
      // auto-select the most recent run instead of an empty pane
      setSel((cur) => cur || (d.runs[0] ? d.runs[0].tag : null));
    }).catch(() => {});
    tick();
    const id = setInterval(tick, 3000);
    return () => { live = false; clearInterval(id); };
  }, []);

  useEffect(() => {
    if (!sel) { setDetail(null); return; }
    let live = true;
    const tick = () => {
      get(`/api/runs/${sel}`).then((d) => live && setDetail(d)).catch(() => live && setDetail(null));
      if (showLog) get(`/api/runs/${sel}/log`).then((d) => live && setLog(d.log)).catch(() => {});
    };
    tick();
    const id = setInterval(tick, 3000);
    return () => { live = false; clearInterval(id); };
  }, [sel, showLog]);

  const resume = async () => {
    if (!sel) return;
    setResuming(true);
    try { await post(`/api/runs/${sel}/resume`, {}); } finally { setResuming(false); }
  };

  const retryFailed = async () => {
    if (!sel) return;
    if (!confirm("Remove the failed forecast records and relaunch the run to retry them?\n" +
                 "Successful forecasts are kept — no paid call is repeated.")) return;
    setRetrying(true);
    try { await post(`/api/runs/${sel}/retry_failed`, {}); } finally { setRetrying(false); }
  };

  return (
    <div className="row">
      <div style={{ width: 360 }}>
        <div className="card">
          <h2>Runs</h2>
          {runs.length === 0 && <p className="muted">No runs found. Compose one under “New run”.</p>}
          {runs.map((r) => (
            <div key={r.tag} className={`card sub ${sel === r.tag ? "selected" : ""}`}
              style={{ cursor: "pointer", padding: "12px 14px", marginBottom: 8 }}
              onClick={() => setSel(r.tag)}>
              <div className="spread" style={{ marginBottom: 4 }}>
                <b style={{ color: "var(--text)" }}>{r.name}</b>
                <span className={`chip ${r.state}`}>{r.state}</span>
              </div>
              <div className="muted small" style={{ marginBottom: 8 }}>
                {r.web ? "web" : "legacy"} · world {r.world} · <span className="num">{r.done}/{r.total}</span>
                {r.errors > 0 && <span className="fail num"> · ⚠ {r.errors} failed</span>}
                {" "}· updated {ago(r.updated_at)}
              </div>
              <Bar done={r.done} total={r.total} errors={r.errors} active={r.state === "RUNNING"} />
            </div>
          ))}
        </div>
      </div>

      <div className="grow">
        {!detail && <div className="card muted">Select a run on the left.</div>}
        {detail && (
          <>
            <div className="card">
              <div className="spread">
                <h2 style={{ margin: 0 }}>{detail.name} <span className="chip world">world {detail.world}</span></h2>
                <span style={{ display: "flex", gap: 8, alignItems: "center" }}>
                  <span className={`chip ${detail.state}`}>{detail.state}</span>
                  {detail.web && (detail.state === "DEAD" || detail.state === "STALLED") && (
                    <button onClick={resume} disabled={resuming}>
                      {resuming ? "Resuming…" : "Resume (nothing lost)"}
                    </button>
                  )}
                  <button onClick={() => onViewResults(detail.tag)}>View results →</button>
                </span>
              </div>
              {detail.hint && <p className="small" style={{ color: detail.state === "DEAD" ? "var(--bad)" : "var(--warn)" }}>{detail.hint}</p>}
              {detail.gate && (
                <p className="gatebadge small">
                  answer-key gate:{" "}
                  {detail.gate.passed
                    ? <span className="ok">PASSED ({detail.gate.seconds}s, world {detail.gate.world})</span>
                    : <span className="fail">FAILED — run aborted before any LLM call</span>}
                </p>
              )}
              <div style={{ margin: "10px 0 6px" }}>
                <Bar done={detail.done} total={detail.total} errors={detail.errors} big active={detail.state === "RUNNING"} />
              </div>
              <div className="muted small">
                {detail.done}/{detail.total} forecasts
                {detail.errors > 0 && <span className="fail num"> · ⚠ {detail.errors} failed</span>}
                {" "}· last file activity {detail.idle_seconds}s ago
                {!detail.web && " · legacy run — resume it by rerunning its .bat"}
              </div>
              {detail.errors > 0 && detail.state !== "RUNNING" && (
                <div className="failbox">
                  <div>
                    <b>{detail.errors} of {detail.done} forecasts FAILED</b> — recorded as errors and
                    excluded from grading. Open the first failed unit's log (below) or Results for the
                    error text; a common cause for <code>:free</code> models is the OpenRouter privacy
                    setting (openrouter.ai/settings/privacy).
                  </div>
                  {detail.web && (
                    <button onClick={retryFailed} disabled={retrying}>
                      {retrying ? "Clearing…" : "Clear failed & retry"}
                    </button>
                  )}
                </div>
              )}
            </div>

            <div className="card">
              <h3>Units (model × preprompt × seed)</h3>
              {detail.units.map((u: any, i: number) => {
                const d = Math.min(u.live_done, u.expected);
                const now = detail.current && detail.current.model === u.model && detail.current.seed === u.seed;
                return (
                  <div className="unit" key={i}>
                    <span className="name" title={u.model}>{u.model}</span>
                    <span className="muted small num">s{u.seed}</span>
                    <Bar done={d} total={u.expected} errors={u.live_errors}
                      active={now && detail.state === "RUNNING"} />
                    <span className="num small" style={{ textAlign: "right", color: now ? "var(--run)" : undefined }}>
                      {d}/{u.expected}{now ? " ● now" : ""}
                      {u.live_errors > 0 && <span className="fail"> · {u.live_errors} failed</span>}
                    </span>
                  </div>
                );
              })}
              <p className="muted small" style={{ marginTop: 10 }}>
                Every forecast is checkpointed the instant it lands. Kill anything, resume any
                time — finished units are skipped, partial units top up. The terminal view still
                works too: <code>dashboard.bat --status runs\{detail.tag}_status.json</code>
              </p>
            </div>

            {detail.web && (
              <div className="card">
                <div className="spread">
                  <h3 style={{ margin: 0 }}>Runner log</h3>
                  <button onClick={() => setShowLog(!showLog)}>{showLog ? "Hide" : "Show"}</button>
                </div>
                {showLog && <pre className="small" style={{ whiteSpace: "pre-wrap", maxHeight: 300, overflow: "auto" }}>{log || "(empty)"}</pre>}
              </div>
            )}
          </>
        )}
      </div>
    </div>
  );
}
