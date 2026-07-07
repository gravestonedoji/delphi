// Thin fetch helpers — the backend computes everything; this file only moves JSON.

async function handle(r: Response) {
  if (!r.ok) {
    let msg = `${r.status}`;
    try {
      const j = await r.json();
      msg = j.detail || JSON.stringify(j);
    } catch {}
    throw new Error(msg);
  }
  return r.json();
}

export const get = (url: string) => fetch(url).then(handle);
export const post = (url: string, body: any) =>
  fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  }).then(handle);
export const put = (url: string, body: any) =>
  fetch(url, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  }).then(handle);
export const del = (url: string) => fetch(url, { method: "DELETE" }).then(handle);

export const fmtPct = (x: number | null | undefined, digits = 0) =>
  x === null || x === undefined || Number.isNaN(x) ? "–" : `${(100 * x).toFixed(digits)}%`;
export const fmt4 = (x: number | null | undefined) =>
  x === null || x === undefined || Number.isNaN(x) ? "–" : x.toFixed(4);
export const fmtUsd = (x: number | null | undefined) =>
  x === null || x === undefined ? "?" : `$${x.toFixed(2)}`;
