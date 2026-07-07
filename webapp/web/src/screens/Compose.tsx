import { useEffect, useMemo, useRef, useState } from "react";
import { get, post, put, fmtUsd } from "../api";

// The run composer. Nothing is hardcoded: any OpenRouter id, any number of
// preprompts/seeds. All selected arms run identical seeds + steps (the backend
// enforces paired fairness); the $ figure is an estimate computed server-side.

export default function Compose({ onLaunched, goPreprompts }: {
  onLaunched: (tag: string) => void;
  goPreprompts: () => void;
}) {
  const [models, setModels] = useState<{ id: string; comment: string }[]>([]);
  const [selModels, setSelModels] = useState<Set<string>>(new Set());
  const [newModel, setNewModel] = useState("");
  const [valid, setValid] = useState<Record<string, any>>({});
  const [validating, setValidating] = useState(false);

  const [prompts, setPrompts] = useState<any[]>([]);
  const [selPrompts, setSelPrompts] = useState<Set<string>>(new Set(["v1-default"]));

  const [name, setName] = useState("");
  const [world, setWorld] = useState("v1");
  const [baseSeed, setBaseSeed] = useState(50000);
  const [nSeeds, setNSeeds] = useState(3);
  const [seedText, setSeedText] = useState("");
  const [steps, setSteps] = useState(100);
  const [stratify, setStratify] = useState(true);
  const [windowLen, setWindowLen] = useState(120);
  const [pathLen, setPathLen] = useState(4000);
  const [workers, setWorkers] = useState(8);
  const [effort, setEffort] = useState("");

  const [estimate, setEstimate] = useState<any>(null);
  const [launching, setLaunching] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    get("/api/models").then((d) => {
      setModels(d.models);
      setSelModels(new Set(d.models.map((m: any) => m.id)));
    });
    get("/api/preprompts").then((d) => setPrompts(d.prompts));
  }, []);

  const seeds = useMemo(() => {
    if (seedText.trim()) {
      return seedText.split(/[\s,;]+/).map((s) => parseInt(s, 10)).filter((n) => !Number.isNaN(n));
    }
    return Array.from({ length: nSeeds }, (_, i) => baseSeed + i * 100);
  }, [seedText, baseSeed, nSeeds]);

  const spec = useMemo(() => ({
    name, world,
    models: [...selModels],
    preprompts: [...selPrompts],
    seeds,
    steps_per_seed: steps,
    stratify,
    window: windowLen,
    path_length: pathLen,
    workers,
    reasoning_effort: effort,
  }), [name, world, selModels, selPrompts, seeds, steps, stratify, windowLen, pathLen, workers, effort]);

  // debounced server-side estimate (exact call count + ballpark $)
  const timer = useRef<number>();
  useEffect(() => {
    window.clearTimeout(timer.current);
    if (!spec.models.length || !spec.preprompts.length || !spec.seeds.length) {
      setEstimate(null);
      return;
    }
    timer.current = window.setTimeout(() => {
      post("/api/estimate", spec).then(setEstimate).catch(() => setEstimate(null));
    }, 400);
    return () => window.clearTimeout(timer.current);
  }, [spec]);

  const toggle = (set: Set<string>, v: string, setter: (s: Set<string>) => void) => {
    const next = new Set(set);
    next.has(v) ? next.delete(v) : next.add(v);
    setter(next);
  };

  const addModel = async () => {
    const id = newModel.trim();
    if (!id) return;
    const d = await put("/api/models", { models: [...models.map((m) => m.id), id] });
    setModels(d.models);
    setSelModels(new Set([...selModels, id]));
    setNewModel("");
  };

  const removeModel = async (id: string) => {
    const d = await put("/api/models", { models: models.map((m) => m.id).filter((x) => x !== id) });
    setModels(d.models);
    const next = new Set(selModels); next.delete(id); setSelModels(next);
  };

  const verify = async () => {
    setValidating(true);
    setValid({});
    try {
      const d = await post("/api/models/validate", { models: [...selModels], world });
      const map: Record<string, any> = {};
      d.results.forEach((r: any) => { map[r.model] = r; });
      setValid(map);
    } finally {
      setValidating(false);
    }
  };

  const launch = async () => {
    setLaunching(true);
    setError("");
    try {
      const d = await post("/api/runs", spec);
      onLaunched(d.tag);
    } catch (e: any) {
      setError(String(e.message || e));
      setLaunching(false);
    }
  };

  const problems: string[] = estimate?.problems || [];
  const canLaunch = spec.models.length > 0 && spec.preprompts.length > 0 &&
    spec.seeds.length > 0 && problems.length === 0 && !launching;
  const nArms = spec.models.length * spec.preprompts.length;

  return (
    <div className="row">
      <div className="grow">
        <div className="card">
          <div className="spread">
            <h2>1 · Models</h2>
            <button onClick={verify} disabled={validating || selModels.size === 0}>
              {validating ? "Verifying (1 cheap call each)…" : "Verify models"}
            </button>
          </div>
          <p className="muted small">
            The list is <code>showdown_models.txt</code> — the CLI showdown reads the same file.
            Check the ones this run should include.{" "}
            <a href="https://openrouter.ai/models" target="_blank" rel="noreferrer">
              browse OpenRouter models ↗
            </a>
          </p>
          <div className="checklist">
            {models.length === 0 && (
              <p className="muted small empty">
                No models loaded — if this persists, the server may be down; otherwise add an
                OpenRouter id below.
              </p>
            )}
            {models.map((m) => (
              <label key={m.id}>
                <input type="checkbox" checked={selModels.has(m.id)}
                  onChange={() => toggle(selModels, m.id, setSelModels)} />
                <span style={{ flex: 1 }}>
                  {m.id} {m.comment && <span className="muted small">— {m.comment}</span>}
                </span>
                {valid[m.id] && (valid[m.id].ok
                  ? <span className="ok small">OK p={valid[m.id].prob?.toFixed(2)}</span>
                  : <span className="fail small" title={valid[m.id].error}>FAIL</span>)}
                <a className="small" onClick={(e) => { e.preventDefault(); removeModel(m.id); }}>remove</a>
              </label>
            ))}
          </div>
          <div style={{ display: "flex", gap: 8, marginTop: 10 }}>
            <input style={{ flex: 1 }} placeholder="add any OpenRouter model id, e.g. google/gemma-3-27b-it"
              value={newModel} onChange={(e) => setNewModel(e.target.value)}
              onKeyDown={(e) => e.key === "Enter" && addModel()} />
            <button onClick={addModel}>Add</button>
          </div>
        </div>

        <div className="card">
          <div className="spread">
            <h2>2 · Preprompts</h2>
            <a onClick={goPreprompts}>edit library →</a>
          </div>
          <p className="muted small">
            The run pairs <b>each selected model with each selected preprompt</b> — same model with
            two preprompts = two arms, graded on identical steps.
          </p>
          <div className="checklist">
            {prompts.length === 0 && (
              <p className="muted small empty">No preprompts loaded — the library seeds itself
                with “v1 default” when the server is up.</p>
            )}
            {prompts.map((p) => (
              <label key={p.slug}>
                <input type="checkbox" checked={selPrompts.has(p.slug)}
                  onChange={() => toggle(selPrompts, p.slug, setSelPrompts)} />
                <span>{p.name} <span className="muted small">({p.slug})</span></span>
              </label>
            ))}
          </div>
        </div>

        <div className="card">
          <h2>3 · Parameters</h2>
          <div className="row">
            <div className="grow">
              <label className="field"><span className="lbl">Run name</span>
                <input style={{ width: "100%" }} value={name} placeholder="e.g. haiku vs flash, humble prompt"
                  onChange={(e) => setName(e.target.value)} /></label>
              <label className="field"><span className="lbl">World</span>
                <select value={world} onChange={(e) => setWorld(e.target.value)}>
                  <option value="v1">v1 — standard (geometric dwell)</option>
                  <option value="v2">v2 — aging (semi-Markov)</option>
                </select></label>
              {world === "v2" && (
                <p className="small" style={{ color: "var(--warn)" }}>
                  v2 grades are NOT comparable with v1 runs (p_true depends on regime age).
                  The answer-key gate runs on the aging world before launch.
                </p>
              )}
              <label className="field"><span className="lbl">Seeds — base + count (or custom list below)</span>
                <span style={{ display: "flex", gap: 8 }}>
                  <input type="number" value={baseSeed} onChange={(e) => setBaseSeed(+e.target.value)} style={{ width: 110 }} />
                  <input type="number" value={nSeeds} min={1} onChange={(e) => setNSeeds(+e.target.value)} style={{ width: 70 }} />
                </span></label>
              <label className="field"><span className="lbl">Custom seed list (optional, comma-separated)</span>
                <input style={{ width: "100%" }} value={seedText} placeholder="overrides base+count"
                  onChange={(e) => setSeedText(e.target.value)} /></label>
              <div className="muted small">seeds: {seeds.join(", ") || "—"}</div>
            </div>
            <div className="grow">
              <label className="field"><span className="lbl">Forecasts per seed (per arm)</span>
                <input type="number" value={steps} min={1} onChange={(e) => setSteps(+e.target.value)} /></label>
              <label className="field" style={{ display: "flex", gap: 8, alignItems: "center" }}>
                <input type="checkbox" checked={stratify} onChange={(e) => setStratify(e.target.checked)} />
                <span>Stratified sampling (oversample turbulent regimes ~35%)</span></label>
              <label className="field"><span className="lbl">Reasoning effort (OpenRouter dial; past test: no effect)</span>
                <select value={effort} onChange={(e) => setEffort(e.target.value)}>
                  <option value="">provider default</option>
                  <option value="none">none</option><option value="low">low</option>
                  <option value="medium">medium</option><option value="high">high</option>
                  <option value="xhigh">xhigh</option>
                </select></label>
              <details>
                <summary>Advanced (window / path length / workers)</summary>
                <label className="field"><span className="lbl">Window (bars shown to the model)</span>
                  <input type="number" value={windowLen} onChange={(e) => setWindowLen(+e.target.value)} /></label>
                <label className="field"><span className="lbl">Path length (world size in bars)</span>
                  <input type="number" value={pathLen} onChange={(e) => setPathLen(+e.target.value)} /></label>
                <label className="field"><span className="lbl">Concurrent workers</span>
                  <input type="number" value={workers} min={1} max={32} onChange={(e) => setWorkers(+e.target.value)} /></label>
              </details>
            </div>
          </div>
        </div>
      </div>

      <div style={{ width: 340 }}>
        <div className="card" style={{ position: "sticky", top: 16 }}>
          <h2>Launch</h2>
          <table>
            <tbody>
              <tr><td>arms (models × preprompts)</td><td className="num">{nArms}</td></tr>
              <tr><td>seeds</td><td className="num">{spec.seeds.length}</td></tr>
              <tr><td>total LLM calls</td><td className="num"><b>{estimate?.total_calls ?? "…"}</b></td></tr>
              <tr><td>estimated cost</td><td className="num"><b>
                {estimate ? (estimate.unknown_pricing?.length
                  ? `${fmtUsd(estimate.total_usd_known)} + ?`
                  : fmtUsd(estimate.total_usd_known)) : "…"}</b></td></tr>
            </tbody>
          </table>
          {estimate?.per_model?.length > 0 && (
            <table style={{ marginTop: 8 }}>
              <tbody>
                {estimate.per_model.map((m: any) => (
                  <tr key={m.model}>
                    <td className="small">{m.model.split("/").pop()}</td>
                    <td className="num small">{m.calls}</td>
                    <td className="num small">{m.usd === null ? "?" : fmtUsd(m.usd)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
          {estimate?.unknown_pricing?.length > 0 && (
            <p className="small" style={{ color: "var(--warn)" }}>
              No catalog pricing for: {estimate.unknown_pricing.join(", ")}
            </p>
          )}
          {estimate?.note && <p className="muted small">{estimate.note}</p>}
          {problems.map((p) => <p key={p} className="small fail">• {p}</p>)}
          {error && <p className="small fail">{error}</p>}
          <button className="primary" style={{ width: "100%", marginTop: 8 }}
            disabled={!canLaunch} onClick={launch}>
            {launching ? "Launching…" : "Run the gate, then launch"}
          </button>
          <p className="muted small" style={{ marginTop: 8 }}>
            The answer-key self-test (~3 s, offline) runs first — no LLM is called unless it
            passes. The run is a detached process: closing this page or killing the server
            loses nothing, and relaunching the same run resumes it.
          </p>
        </div>
      </div>
    </div>
  );
}
