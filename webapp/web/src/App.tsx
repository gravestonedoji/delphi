import { useEffect, useState } from "react";
import Compose from "./screens/Compose";
import Preprompts from "./screens/Preprompts";
import Monitor from "./screens/Monitor";
import Results from "./screens/Results";

export type Tab = "compose" | "preprompts" | "monitor" | "results";

const ICONS: Record<Tab, JSX.Element> = {
  compose: (
    <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round">
      <circle cx="12" cy="12" r="9" /><line x1="12" y1="8" x2="12" y2="16" /><line x1="8" y1="12" x2="16" y2="12" />
    </svg>
  ),
  preprompts: (
    <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round">
      <path d="M4 19.5A2.5 2.5 0 0 1 6.5 17H20" /><path d="M6.5 2H20v20H6.5A2.5 2.5 0 0 1 4 19.5v-15A2.5 2.5 0 0 1 6.5 2z" />
    </svg>
  ),
  monitor: (
    <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round">
      <polyline points="22 12 18 12 15 21 9 3 6 12 2 12" />
    </svg>
  ),
  results: (
    <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round">
      <line x1="18" y1="20" x2="18" y2="10" /><line x1="12" y1="20" x2="12" y2="4" /><line x1="6" y1="20" x2="6" y2="14" />
    </svg>
  ),
};

const TITLES: Record<Tab, [string, string]> = {
  compose: ["New run", "Pick models and preprompts, set the world, see the cost — then launch."],
  preprompts: ["Preprompts", "Named system prompts. A run pairs every selected model with every selected preprompt."],
  monitor: ["Monitor", "Live progress. Runs are detached processes — nothing here can kill one."],
  results: ["Results", "Graded against the answer key: the truth a real market can never show you."],
};

export default function App() {
  const [tab, setTab] = useState<Tab>("monitor");
  // cross-screen navigation: monitor → results for a tag, compose → monitor after launch
  const [focusTag, setFocusTag] = useState<string | null>(null);
  // server reachability — fetch errors are otherwise silent, which left blank
  // screens when a tab outlived the server. Screens remount (and refetch) on
  // reconnect via the key below.
  const [online, setOnline] = useState(true);
  useEffect(() => {
    let live = true;
    const tick = () =>
      fetch("/api/health").then((r) => live && setOnline(r.ok)).catch(() => live && setOnline(false));
    tick();
    const id = setInterval(tick, 5000);
    return () => { live = false; clearInterval(id); };
  }, []);

  const goMonitor = (tag: string | null) => { setFocusTag(tag); setTab("monitor"); };
  const goResults = (tag: string | null) => { setFocusTag(tag); setTab("results"); };

  return (
    <div className="shell">
      <aside className="sidebar">
        <div className="brand">
          <div className="name">Delphi</div>
          <div className="tag">calibration wind tunnel</div>
        </div>
        <nav className="nav">
          {([
            ["compose", "New run"],
            ["preprompts", "Preprompts"],
            ["monitor", "Monitor"],
            ["results", "Results"],
          ] as [Tab, string][]).map(([id, label]) => (
            <div key={id} className={`item ${tab === id ? "active" : ""}`} onClick={() => setTab(id)}>
              {ICONS[id]}{label}
            </div>
          ))}
        </nav>
        <div className="sidefoot">
          Runs survive this window, the browser, and the server — relaunching always resumes.
        </div>
      </aside>

      <main className="content">
        {!online && (
          <div className="offline">
            Server unreachable — restart <code>delphi_web.bat</code>, then this page reconnects by
            itself. Running experiments are detached processes and are NOT affected.
          </div>
        )}
        <div className="pagehead">
          <h1>{TITLES[tab][0]}</h1>
          <div className="sub">{TITLES[tab][1]}</div>
        </div>
        <div key={String(online)}>
          {tab === "compose" && <Compose onLaunched={goMonitor} goPreprompts={() => setTab("preprompts")} />}
          {tab === "preprompts" && <Preprompts />}
          {tab === "monitor" && <Monitor focusTag={focusTag} onViewResults={goResults} />}
          {tab === "results" && <Results focusTag={focusTag} />}
        </div>
      </main>
    </div>
  );
}
