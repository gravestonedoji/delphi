import { useEffect, useState } from "react";
import { get, post, put, del } from "../api";

// The preprompt library: named system prompts, seeded from prompts/market.txt
// as "v1 default" (read-only — duplicate it to iterate).

export default function Preprompts() {
  const [prompts, setPrompts] = useState<any[]>([]);
  const [editing, setEditing] = useState<string | null>(null);
  const [draft, setDraft] = useState({ name: "", notes: "", text: "" });
  const [creating, setCreating] = useState(false);
  const [msg, setMsg] = useState("");

  const reload = () => get("/api/preprompts").then((d) => setPrompts(d.prompts));
  useEffect(() => { reload(); }, []);

  const flash = (m: string) => { setMsg(m); setTimeout(() => setMsg(""), 2500); };

  const startCreate = (seedFrom?: any) => {
    setCreating(true);
    setEditing(null);
    setDraft({
      name: seedFrom ? `${seedFrom.name} copy` : "",
      notes: seedFrom ? `Based on ${seedFrom.slug}` : "",
      text: seedFrom ? seedFrom.text : "",
    });
  };

  const startEdit = (p: any) => {
    setCreating(false);
    setEditing(p.slug);
    setDraft({ name: p.name, notes: p.notes || "", text: p.text });
  };

  const save = async () => {
    try {
      if (creating) {
        await post("/api/preprompts", draft);
        flash("created");
      } else if (editing) {
        await put(`/api/preprompts/${editing}`, draft);
        flash("saved");
      }
      setCreating(false);
      setEditing(null);
      reload();
    } catch (e: any) {
      flash(String(e.message || e));
    }
  };

  const remove = async (slug: string) => {
    if (!confirm(`Delete preprompt "${slug}" from the library? Past runs that used it keep working.`)) return;
    try { await del(`/api/preprompts/${slug}`); reload(); } catch (e: any) { flash(String(e.message || e)); }
  };

  const editorOpen = creating || editing !== null;

  return (
    <div className="row">
      <div className="grow">
        <div className="card spread">
          <div>
            <h2>Preprompt library</h2>
            <p className="muted small" style={{ margin: 0 }}>
              A preprompt is the system prompt an arm forecasts with. A run pairs every selected
              model with every selected preprompt — the cleanest A/B is the same model with two
              preprompts on identical steps.
            </p>
          </div>
          <button className="primary" onClick={() => startCreate()}>New preprompt</button>
        </div>

        {prompts.map((p) => (
          <div className="card promptcard" key={p.slug}>
            <div className="spread">
              <h3>
                {p.name} <span className="muted small">({p.slug})</span>
                {p.builtin && <span className="chip world" style={{ marginLeft: 8 }}>built-in · read-only</span>}
              </h3>
              <span style={{ display: "flex", gap: 8 }}>
                <button onClick={() => startCreate(p)}>Duplicate</button>
                {!p.builtin && <button onClick={() => startEdit(p)}>Edit</button>}
                {!p.builtin && <button className="danger" onClick={() => remove(p.slug)}>Delete</button>}
              </span>
            </div>
            {p.notes && <p className="muted small">{p.notes}</p>}
            <details>
              <summary>show text ({p.text.length} chars)</summary>
              <pre>{p.text}</pre>
            </details>
          </div>
        ))}
      </div>

      {editorOpen && (
        <div style={{ width: 520 }}>
          <div className="card" style={{ position: "sticky", top: 16 }}>
            <h2>{creating ? "New preprompt" : `Edit: ${editing}`}</h2>
            <label className="field"><span className="lbl">Name</span>
              <input style={{ width: "100%" }} value={draft.name}
                onChange={(e) => setDraft({ ...draft, name: e.target.value })} /></label>
            <label className="field"><span className="lbl">Notes (what's the hypothesis?)</span>
              <input style={{ width: "100%" }} value={draft.notes}
                onChange={(e) => setDraft({ ...draft, notes: e.target.value })} /></label>
            <label className="field"><span className="lbl">System prompt text</span>
              <textarea rows={22} value={draft.text}
                onChange={(e) => setDraft({ ...draft, text: e.target.value })} /></label>
            <div style={{ display: "flex", gap: 8 }}>
              <button className="primary" onClick={save}>Save</button>
              <button onClick={() => { setCreating(false); setEditing(null); }}>Cancel</button>
            </div>
            <p className="muted small" style={{ marginTop: 8 }}>
              Keep the JSON output protocol section intact — the harness parses
              <code>forecast_probability</code> (and optionally <code>regime_claim</code>) from
              the model's JSON reply.
            </p>
          </div>
        </div>
      )}
      {msg && <div className="toast">{msg}</div>}
    </div>
  );
}
