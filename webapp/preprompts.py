"""The preprompt library — named system prompts a run can pair with any model.

Each prompt is one file, prompts/library/<slug>.txt, picked up by the existing
forecaster via prompt_mode="library/<slug>" (load_system_prompt resolves
prompts/<prompt_mode>.txt). prompts/library/index.json holds the display
metadata. The library is seeded from prompts/market.txt as "v1 default";
prompts/market.txt itself is never touched, so the CLI and the .bat runners
keep their prompt exactly as-is.
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path as FsPath

from .runspec import PROMPT_LIBRARY

INDEX = PROMPT_LIBRARY / "index.json"
MARKET_TXT = PROMPT_LIBRARY.parent / "market.txt"

DEFAULT_SLUG = "v1-default"


def _read_index() -> dict:
    if INDEX.exists():
        return json.loads(INDEX.read_text(encoding="utf-8"))
    return {"prompts": []}


def _write_index(idx: dict) -> None:
    PROMPT_LIBRARY.mkdir(parents=True, exist_ok=True)
    INDEX.write_text(json.dumps(idx, indent=2), encoding="utf-8")


def bootstrap() -> None:
    """Seed the library with prompts/market.txt as 'v1 default' (idempotent)."""
    idx = _read_index()
    if any(p["slug"] == DEFAULT_SLUG for p in idx["prompts"]):
        return
    PROMPT_LIBRARY.mkdir(parents=True, exist_ok=True)
    (PROMPT_LIBRARY / f"{DEFAULT_SLUG}.txt").write_text(
        MARKET_TXT.read_text(encoding="utf-8"), encoding="utf-8")
    idx["prompts"].append({
        "slug": DEFAULT_SLUG,
        "name": "v1 default",
        "notes": "Seeded from prompts/market.txt — the prompt every experiment so far used.",
        "builtin": True,
        "created_at": time.time(),
        "updated_at": time.time(),
    })
    _write_index(idx)


def list_prompts() -> list[dict]:
    bootstrap()
    out = []
    for meta in _read_index()["prompts"]:
        path = PROMPT_LIBRARY / f"{meta['slug']}.txt"
        out.append({**meta, "text": path.read_text(encoding="utf-8") if path.exists() else ""})
    return out


def make_slug(name: str) -> str:
    base = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-") or "prompt"
    slug, n = base, 2
    existing = {p["slug"] for p in _read_index()["prompts"]}
    while slug in existing:
        slug, n = f"{base}-{n}", n + 1
    return slug


def create_prompt(name: str, text: str, notes: str = "") -> dict:
    bootstrap()
    if not name.strip():
        raise ValueError("prompt name is required")
    if not text.strip():
        raise ValueError("prompt text is required")
    idx = _read_index()
    slug = make_slug(name)
    (PROMPT_LIBRARY / f"{slug}.txt").write_text(text, encoding="utf-8")
    meta = {"slug": slug, "name": name, "notes": notes, "builtin": False,
            "created_at": time.time(), "updated_at": time.time()}
    idx["prompts"].append(meta)
    _write_index(idx)
    return meta


def update_prompt(slug: str, name: str | None = None, text: str | None = None,
                  notes: str | None = None) -> dict:
    idx = _read_index()
    meta = next((p for p in idx["prompts"] if p["slug"] == slug), None)
    if meta is None:
        raise KeyError(f"no preprompt {slug!r}")
    if meta.get("builtin") and text is not None:
        raise ValueError("the built-in 'v1 default' text is read-only — duplicate it to edit")
    if name is not None:
        meta["name"] = name
    if notes is not None:
        meta["notes"] = notes
    if text is not None:
        (PROMPT_LIBRARY / f"{slug}.txt").write_text(text, encoding="utf-8")
    meta["updated_at"] = time.time()
    _write_index(idx)
    return meta


def delete_prompt(slug: str) -> None:
    idx = _read_index()
    meta = next((p for p in idx["prompts"] if p["slug"] == slug), None)
    if meta is None:
        raise KeyError(f"no preprompt {slug!r}")
    if meta.get("builtin"):
        raise ValueError("the built-in 'v1 default' prompt cannot be deleted")
    idx["prompts"] = [p for p in idx["prompts"] if p["slug"] != slug]
    _write_index(idx)
    # The .txt stays on disk: a resumable run that referenced this prompt must
    # still be able to top up. Delete only hides it from the library UI.
