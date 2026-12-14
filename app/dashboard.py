"""Zero-cost Marimo HTML-WASM Explorer for cellgemma-gate (Pyodide-safe)."""

import marimo

__generated_with = "0.26.1"
app = marimo.App(
    width="medium",
    app_title="cellgemma-gate — EvalOps & Contract Flight Recorder",
)


@app.cell
def _():
    import html
    import json
    import urllib.request
    from pathlib import Path

    import marimo as mo

    def esc(value: object) -> str:
        return html.escape(str(value), quote=True)

    def svg_icon(name: str, size: int = 16) -> str:
        paths = {
            "dna": (
                '<path d="M7 2c0 4 6 4 6 8s-6 4-6 8"/>'
                '<path d="M13 2c0 4-6 4-6 8s6 4 6 8"/>'
                '<line x1="7.5" y1="5" x2="12.5" y2="5"/>'
                '<line x1="7.5" y1="15" x2="12.5" y2="15"/>'
            ),
            "check": '<polyline points="4 10.5 8 14.5 16 6.5"/>',
            "warn": (
                '<path d="M10 3L2.5 16.5h15L10 3z"/>'
                '<line x1="10" y1="8.5" x2="10" y2="12"/>'
                '<circle cx="10" cy="14.2" r="0.6" fill="currentColor"/>'
            ),
            "fail": (
                '<circle cx="10" cy="10" r="7.5"/>'
                '<line x1="7.5" y1="7.5" x2="12.5" y2="12.5"/>'
                '<line x1="12.5" y1="7.5" x2="7.5" y2="12.5"/>'
            ),
            "shield": ('<path d="M10 2.5L4 5v4.5c0 3.8 2.6 7 6 8 3.4-1 6-4.2 6-8V5l-6-2.5z"/>'),
            "layers": (
                '<polygon points="10 2.5 2.5 6.5 10 10.5 17.5 6.5 10 2.5"/>'
                '<polyline points="2.5 10.5 10 14.5 17.5 10.5"/>'
                '<polyline points="2.5 14 10 18 17.5 14"/>'
            ),
            "clock": '<circle cx="10" cy="10" r="7.5"/><polyline points="10 5.5 10 10 13 11.5"/>',
            "activity": '<polyline points="2 10 5.5 10 8 4 12 16 14.5 10 18 10"/>',
        }
        body = paths.get(name, paths["activity"])
        return (
            f'<svg width="{size}" height="{size}" viewBox="0 0 20 20" fill="none" '
            'stroke="currentColor" stroke-width="1.75" stroke-linecap="round" '
            f'stroke-linejoin="round" aria-hidden="true">{body}</svg>'
        )

    def status_pill(status: str) -> str:
        norm = str(status or "UNKNOWN").upper()
        if norm == "PASS":
            cls, icon = "cg-pill cg-pill-sage", "check"
        elif norm == "WARN":
            cls, icon = "cg-pill cg-pill-butter", "warn"
        elif norm == "FAIL":
            cls, icon = "cg-pill cg-pill-blush", "fail"
        else:
            cls, icon = "cg-pill cg-pill-peri", "activity"
        return f'<span class="{cls}">{svg_icon(icon, 13)}<span>{esc(norm)}</span></span>'

    return Path, esc, json, mo, status_pill, svg_icon, urllib


@app.cell
def _(Path, json, mo, urllib):
    cache_candidates = [
        Path("cache/results_cache.json"),
        Path(__file__).resolve().parent.parent / "cache" / "results_cache.json",
    ]
    loaded_payload = None
    cache_source = "none"

    for candidate in cache_candidates:
        if candidate.exists():
            raw = candidate.read_text(encoding="utf-8").strip()
            if raw:
                loaded_payload = json.loads(raw)
                cache_source = str(candidate)
                break

    if loaded_payload is None:
        loc = mo.notebook_location()
        loc_str = str(loc) if loc is not None else ""
        if loc_str.startswith(("http://", "https://")):
            base_url = loc_str.rstrip("/")
            if base_url.endswith("/index.html"):
                base_url = base_url[: -len("/index.html")]
            remote_url = f"{base_url}/cache/results_cache.json"
            raw_remote = ""
            try:
                from pyodide.http import open_url

                raw_remote = open_url(remote_url).read().strip()
            except Exception:
                try:
                    with urllib.request.urlopen(remote_url, timeout=5) as resp:
                        raw_remote = resp.read().decode("utf-8").strip()
                except Exception:
                    raw_remote = ""
            if raw_remote:
                loaded_payload = json.loads(raw_remote)
                cache_source = "cache/results_cache.json"

    upload_widget = mo.ui.file(
        filetypes=[".json"],
        multiple=False,
        label="Inspect another local results_cache.json exported from Colab/GPU",
    )
    return cache_source, loaded_payload, upload_widget


@app.cell
def _(cache_source, esc, json, loaded_payload, mo, svg_icon, upload_widget):
    active_payload = loaded_payload
    active_source = cache_source

    if upload_widget.value:
        uploaded_bytes = upload_widget.value[0].contents
        active_payload = json.loads(uploaded_bytes.decode("utf-8"))
        active_source = f"uploaded:{upload_widget.value[0].name}"

    prov = active_payload.get("provenance", {}) if isinstance(active_payload, dict) else {}
    runs_preview = active_payload.get("runs", []) if isinstance(active_payload, dict) else []
    is_generated = prov.get("_generated") is True

    if active_payload is None:
        prov_pill = (
            f'<span class="cg-pill cg-pill-butter">'
            f"{svg_icon('warn', 14)}<span>Awaiting GPU Cache</span></span>"
        )
        runtime_pill = (
            f'<span class="cg-pill cg-pill-peri">'
            f"{svg_icon('layers', 14)}<span>No Cache Loaded</span></span>"
        )
    elif is_generated:
        prov_pill = (
            f'<span class="cg-pill cg-pill-sage">'
            f"{svg_icon('check', 14)}<span>Verified _generated=true</span></span>"
        )
        runtime_pill = (
            f'<span class="cg-pill cg-pill-peri">'
            f"{svg_icon('layers', 14)}"
            f"<span>{esc(prov.get('runtime', 'unknown'))} · "
            f"{esc(prov.get('quantization', 'none'))}</span></span>"
        )
    else:
        prov_pill = (
            f'<span class="cg-pill cg-pill-blush">'
            f"{svg_icon('fail', 14)}<span>Unverified _generated</span></span>"
        )
        runtime_pill = (
            f'<span class="cg-pill cg-pill-peri">'
            f"{svg_icon('layers', 14)}"
            f"<span>{esc(prov.get('runtime', 'unknown'))}</span></span>"
        )

    dashboard_css = """
:root {
  color-scheme: light dark;
  --cg-bg-light: #f7f5f0;
  --cg-bg-dark: #131817;
  --cg-surface-light: #fcfbf8;
  --cg-surface-dark: #1b2220;
  --cg-surface-alt-light: #edf1eb;
  --cg-surface-alt-dark: #232c29;
  --cg-border-light: #d7ded6;
  --cg-border-dark: #303d38;
  --cg-ink-light: #1d2522;
  --cg-ink-dark: #edf2ee;
  --cg-muted-light: #4b5a54;
  --cg-muted-dark: #a6b5ae;
  --cg-sage-bg-light: #e2f1e7;
  --cg-sage-bg-dark: #1d3429;
  --cg-sage-border-light: #a8d0b7;
  --cg-sage-border-dark: #355e49;
  --cg-sage-ink-light: #1c5b3e;
  --cg-sage-ink-dark: #8fd3af;
  --cg-butter-bg-light: #fdf1da;
  --cg-butter-bg-dark: #362b19;
  --cg-butter-border-light: #e6c68b;
  --cg-butter-border-dark: #69522a;
  --cg-butter-ink-light: #784a0c;
  --cg-butter-ink-dark: #efc879;
  --cg-blush-bg-light: #fbe7ea;
  --cg-blush-bg-dark: #392125;
  --cg-blush-border-light: #e5b2b9;
  --cg-blush-border-dark: #6c3b43;
  --cg-blush-ink-light: #892b36;
  --cg-blush-ink-dark: #f2a5ae;
  --cg-peri-bg-light: #e8edfa;
  --cg-peri-bg-dark: #22293e;
  --cg-peri-border-light: #bcc8eb;
  --cg-peri-border-dark: #414e75;
  --cg-peri-ink-light: #2d4385;
  --cg-peri-ink-dark: #aec1f8;
  --cg-lilac-bg-light: #f2e8f7;
  --cg-lilac-bg-dark: #2f2339;
  --cg-lilac-border-light: #d3bbe2;
  --cg-lilac-border-dark: #5a426d;
  --cg-lilac-ink-light: #5b3378;
  --cg-lilac-ink-dark: #d5b3ec;
  --cg-bg: var(--cg-bg-light);
  --cg-surface: var(--cg-surface-light);
  --cg-surface-alt: var(--cg-surface-alt-light);
  --cg-border: var(--cg-border-light);
  --cg-ink: var(--cg-ink-light);
  --cg-muted: var(--cg-muted-light);
  --cg-sage-bg: var(--cg-sage-bg-light);
  --cg-sage-border: var(--cg-sage-border-light);
  --cg-sage-ink: var(--cg-sage-ink-light);
  --cg-butter-bg: var(--cg-butter-bg-light);
  --cg-butter-border: var(--cg-butter-border-light);
  --cg-butter-ink: var(--cg-butter-ink-light);
  --cg-blush-bg: var(--cg-blush-bg-light);
  --cg-blush-border: var(--cg-blush-border-light);
  --cg-blush-ink: var(--cg-blush-ink-light);
  --cg-peri-bg: var(--cg-peri-bg-light);
  --cg-peri-border: var(--cg-peri-border-light);
  --cg-peri-ink: var(--cg-peri-ink-light);
  --cg-lilac-bg: var(--cg-lilac-bg-light);
  --cg-lilac-border: var(--cg-lilac-border-light);
  --cg-lilac-ink: var(--cg-lilac-ink-light);
  --cg-font-sans: ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI",
    sans-serif;
  --cg-font-mono: "Fira Mono", "JetBrains Mono", "SFMono-Regular", ui-monospace, Menlo, monospace;
  --content-width-medium: 1160px;
  --background: var(--cg-bg);
  --foreground: var(--cg-ink);
  --card: var(--cg-surface);
  --card-foreground: var(--cg-ink);
  --popover: var(--cg-surface);
  --popover-foreground: var(--cg-ink);
  --primary: var(--cg-sage-ink);
  --primary-foreground: var(--cg-surface);
  --secondary: var(--cg-surface-alt);
  --secondary-foreground: var(--cg-ink);
  --muted: var(--cg-surface-alt);
  --muted-foreground: var(--cg-muted);
  --accent: var(--cg-sage-bg);
  --accent-foreground: var(--cg-sage-ink);
  --border: var(--cg-border);
  --input: var(--cg-border);
  --ring: var(--cg-sage-ink);
  --radius: 12px;
  accent-color: var(--cg-sage-ink);
  scrollbar-color: var(--cg-border) var(--cg-bg);
}
@media (prefers-color-scheme: dark) {
  :root:not(.light) {
    --cg-bg: var(--cg-bg-dark);
    --cg-surface: var(--cg-surface-dark);
    --cg-surface-alt: var(--cg-surface-alt-dark);
    --cg-border: var(--cg-border-dark);
    --cg-ink: var(--cg-ink-dark);
    --cg-muted: var(--cg-muted-dark);
    --cg-sage-bg: var(--cg-sage-bg-dark);
    --cg-sage-border: var(--cg-sage-border-dark);
    --cg-sage-ink: var(--cg-sage-ink-dark);
    --cg-butter-bg: var(--cg-butter-bg-dark);
    --cg-butter-border: var(--cg-butter-border-dark);
    --cg-butter-ink: var(--cg-butter-ink-dark);
    --cg-blush-bg: var(--cg-blush-bg-dark);
    --cg-blush-border: var(--cg-blush-border-dark);
    --cg-blush-ink: var(--cg-blush-ink-dark);
    --cg-peri-bg: var(--cg-peri-bg-dark);
    --cg-peri-border: var(--cg-peri-border-dark);
    --cg-peri-ink: var(--cg-peri-ink-dark);
    --cg-lilac-bg: var(--cg-lilac-bg-dark);
    --cg-lilac-border: var(--cg-lilac-border-dark);
    --cg-lilac-ink: var(--cg-lilac-ink-dark);
  }
}
.dark {
  --cg-bg: var(--cg-bg-dark);
  --cg-surface: var(--cg-surface-dark);
  --cg-surface-alt: var(--cg-surface-alt-dark);
  --cg-border: var(--cg-border-dark);
  --cg-ink: var(--cg-ink-dark);
  --cg-muted: var(--cg-muted-dark);
  --cg-sage-bg: var(--cg-sage-bg-dark);
  --cg-sage-border: var(--cg-sage-border-dark);
  --cg-sage-ink: var(--cg-sage-ink-dark);
  --cg-butter-bg: var(--cg-butter-bg-dark);
  --cg-butter-border: var(--cg-butter-border-dark);
  --cg-butter-ink: var(--cg-butter-ink-dark);
  --cg-blush-bg: var(--cg-blush-bg-dark);
  --cg-blush-border: var(--cg-blush-border-dark);
  --cg-blush-ink: var(--cg-blush-ink-dark);
  --cg-peri-bg: var(--cg-peri-bg-dark);
  --cg-peri-border: var(--cg-peri-border-dark);
  --cg-peri-ink: var(--cg-peri-ink-dark);
  --cg-lilac-bg: var(--cg-lilac-bg-dark);
  --cg-lilac-border: var(--cg-lilac-border-dark);
  --cg-lilac-ink: var(--cg-lilac-ink-dark);
}
html, body, #App, .marimo {
  background-color: var(--cg-bg) !important;
  color: var(--cg-ink);
  font-family: var(--cg-font-sans);
}
::selection {
  background: color-mix(in oklab, var(--cg-sage-ink) 22%, transparent);
  color: var(--cg-ink);
}
a { text-underline-offset: 0.18em; }
:focus-visible { outline: 2px solid var(--cg-sage-ink); outline-offset: 2px; }
.cg-header {
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: flex-start;
  gap: 1rem 1.5rem;
  padding: 1.25rem 1.35rem;
  background: var(--cg-surface);
  border: 1px solid var(--cg-border);
  border-radius: 14px;
}
.cg-brand-row {
  display: flex;
  align-items: flex-start;
  gap: 0.9rem;
  min-width: 0;
  flex: 1 1 320px;
}
.cg-mark {
  display: grid;
  place-items: center;
  inline-size: 42px;
  block-size: 42px;
  flex-shrink: 0;
  border-radius: 12px;
  background: var(--cg-sage-bg);
  border: 1px solid var(--cg-sage-border);
  color: var(--cg-sage-ink);
}
.cg-title-wrap { min-width: 0; }
.cg-title-line { display: flex; flex-wrap: wrap; align-items: center; gap: 0.6rem; }
.cg-title {
  margin: 0;
  font-size: 1.45rem;
  line-height: 1.2;
  font-weight: 700;
  letter-spacing: -0.02em;
  color: var(--cg-ink);
  text-wrap: balance;
}
.cg-subtitle {
  margin: 0.35rem 0 0;
  font-size: 0.92rem;
  line-height: 1.45;
  color: var(--cg-muted);
  max-width: 68ch;
}
.cg-header-badges { display: flex; flex-wrap: wrap; align-items: center; gap: 0.5rem; }
.cg-pill {
  display: inline-flex;
  align-items: center;
  gap: 0.38rem;
  padding: 0.3rem 0.7rem;
  border-radius: 999px;
  font-size: 0.78rem;
  font-weight: 600;
  line-height: 1.2;
  border: 1px solid var(--cg-border);
  background: var(--cg-surface-alt);
  color: var(--cg-ink);
  white-space: nowrap;
}
.cg-pill-sage {
  background: var(--cg-sage-bg);
  border-color: var(--cg-sage-border);
  color: var(--cg-sage-ink);
}
.cg-pill-butter {
  background: var(--cg-butter-bg);
  border-color: var(--cg-butter-border);
  color: var(--cg-butter-ink);
}
.cg-pill-blush {
  background: var(--cg-blush-bg);
  border-color: var(--cg-blush-border);
  color: var(--cg-blush-ink);
}
.cg-pill-peri {
  background: var(--cg-peri-bg);
  border-color: var(--cg-peri-border);
  color: var(--cg-peri-ink);
}
.cg-pill-lilac {
  background: var(--cg-lilac-bg);
  border-color: var(--cg-lilac-border);
  color: var(--cg-lilac-ink);
}
.cg-banner {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 0.75rem 1.25rem;
  padding: 0.85rem 1.15rem;
  border-radius: 12px;
  border: 1px solid var(--cg-border);
  background: var(--cg-surface);
  font-size: 0.9rem;
  line-height: 1.45;
}
.cg-banner-sage {
  background: var(--cg-sage-bg);
  border-color: var(--cg-sage-border);
  color: var(--cg-sage-ink);
}
.cg-banner-butter {
  background: var(--cg-butter-bg);
  border-color: var(--cg-butter-border);
  color: var(--cg-butter-ink);
}
.cg-banner-blush {
  background: var(--cg-blush-bg);
  border-color: var(--cg-blush-border);
  color: var(--cg-blush-ink);
}
.cg-banner-main {
  display: flex;
  align-items: center;
  gap: 0.65rem;
  min-width: 0;
  flex: 1 1 320px;
}
.cg-banner-meta {
  display: flex;
  flex-wrap: wrap;
  gap: 0.5rem;
  font-family: var(--cg-font-mono);
  font-size: 0.78rem;
  font-variant-numeric: tabular-nums;
}
.cg-kpi-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
  gap: 0.85rem;
}
.cg-kpi {
  display: flex;
  flex-direction: column;
  gap: 0.35rem;
  padding: 0.95rem 1.1rem;
  border-radius: 12px;
  border: 1px solid var(--cg-border);
  background: var(--cg-surface);
}
.cg-kpi-sage {
  background: color-mix(in oklab, var(--cg-sage-bg) 52%, var(--cg-surface));
  border-color: var(--cg-sage-border);
}
.cg-kpi-butter {
  background: color-mix(in oklab, var(--cg-butter-bg) 52%, var(--cg-surface));
  border-color: var(--cg-butter-border);
}
.cg-kpi-peri {
  background: color-mix(in oklab, var(--cg-peri-bg) 52%, var(--cg-surface));
  border-color: var(--cg-peri-border);
}
.cg-kpi-lilac {
  background: color-mix(in oklab, var(--cg-lilac-bg) 52%, var(--cg-surface));
  border-color: var(--cg-lilac-border);
}
.cg-kpi-label {
  display: flex;
  align-items: center;
  gap: 0.4rem;
  font-size: 0.78rem;
  font-weight: 600;
  color: var(--cg-muted);
}
.cg-kpi-val {
  font-size: 1.38rem;
  font-weight: 700;
  letter-spacing: -0.02em;
  line-height: 1.2;
  font-variant-numeric: tabular-nums;
  color: var(--cg-ink);
}
.cg-kpi-sub { font-size: 0.8rem; color: var(--cg-muted); font-variant-numeric: tabular-nums; }
[role="tablist"] {
  background: var(--cg-surface) !important;
  border: 1px solid var(--cg-border) !important;
  border-radius: 12px !important;
  padding: 0.3rem !important;
  gap: 0.25rem !important;
  overflow-x: auto !important;
}
[role="tab"] {
  position: relative;
  border-radius: 9px !important;
  padding: 0.48rem 0.9rem !important;
  font-weight: 600 !important;
  color: var(--cg-muted) !important;
  transition: background-color 160ms ease, color 160ms ease;
}
[role="tab"]:hover {
  background: var(--cg-surface-alt) !important;
  color: var(--cg-ink) !important;
}
[role="tab"][aria-selected="true"] {
  background: var(--cg-sage-bg) !important;
  color: var(--cg-sage-ink) !important;
}
[role="tab"][aria-selected="true"]::after {
  content: "";
  position: absolute;
  inset: auto 0.65rem 0.15rem;
  border-block-end: 2.5px solid var(--cg-sage-ink);
}
.cg-section { display: flex; flex-direction: column; gap: 1rem; padding-top: 0.4rem; }
.cg-panel {
  padding: 1.15rem 1.25rem;
  border-radius: 12px;
  border: 1px solid var(--cg-border);
  background: var(--cg-surface);
}
.cg-h2 {
  margin: 0 0 0.35rem;
  font-size: 1.12rem;
  font-weight: 700;
  letter-spacing: -0.015em;
  color: var(--cg-ink);
  text-wrap: balance;
}
.cg-h3 {
  margin: 0 0 0.4rem;
  font-size: 0.98rem;
  font-weight: 650;
  color: var(--cg-ink);
  text-wrap: balance;
}
.cg-prose {
  margin: 0;
  font-size: 0.9rem;
  line-height: 1.55;
  color: var(--cg-muted);
  max-width: 72ch;
}
.cg-prose code, .cg-code {
  font-family: var(--cg-font-mono);
  font-size: 0.84em;
  padding: 0.12rem 0.36rem;
  border-radius: 6px;
  background: var(--cg-surface-alt);
  border: 1px solid var(--cg-border);
  color: var(--cg-ink);
}
.cg-table-wrap {
  overflow: auto;
  max-inline-size: 100%;
  max-block-size: min(480px, 75vh);
  container-type: inline-size;
  border: 1px solid var(--cg-border);
  border-radius: 12px;
  background: var(--cg-surface);
}
.cg-table {
  width: 100%;
  border-collapse: separate;
  border-spacing: 0;
  font-size: 0.86rem;
  line-height: 1.4;
  font-variant-numeric: tabular-nums;
}
.cg-table thead { position: sticky; inset-block-start: 0; z-index: 2; }
.cg-table th {
  text-align: left;
  padding: 0.68rem 0.85rem;
  font-size: 0.77rem;
  font-weight: 700;
  letter-spacing: 0.01em;
  color: var(--cg-muted);
  background: var(--cg-surface-alt);
  border-bottom: 1px solid var(--cg-border);
  white-space: nowrap;
}
.cg-table td {
  padding: 0.68rem 0.85rem;
  border-bottom: 1px solid var(--cg-border);
  color: var(--cg-ink);
  vertical-align: top;
}
.cg-table tbody tr:last-child td { border-bottom: none; }
.cg-table tbody tr:hover td {
  background: color-mix(in oklab, var(--cg-sage-bg) 32%, var(--cg-surface));
}
.cg-num {
  text-align: right !important;
  font-family: var(--cg-font-mono);
  font-size: 0.82rem;
  white-space: nowrap;
}
@container (width < 580px) {
  .cg-table, .cg-table thead, .cg-table tbody, .cg-table tr, .cg-table th, .cg-table td {
    display: block;
  }
  .cg-table thead { display: none; }
  .cg-table tbody tr { padding: 0.65rem 0.85rem; border-bottom: 1px solid var(--cg-border); }
  .cg-table tbody tr:last-child { border-bottom: none; }
  .cg-table td {
    border-bottom: none;
    padding: 0.25rem 0;
    display: flex;
    justify-content: space-between;
    gap: 0.75rem;
    text-align: left !important;
  }
  .cg-table td::before {
    content: attr(data-label);
    font-weight: 650;
    color: var(--cg-muted);
    flex-shrink: 0;
  }
}
.cg-viz-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
  gap: 0.9rem;
}
.cg-cards-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(290px, 1fr));
  gap: 0.9rem;
}
.cg-scope-card {
  display: flex;
  flex-direction: column;
  gap: 0.55rem;
  padding: 1.1rem 1.2rem;
  border-radius: 12px;
  border: 1px solid var(--cg-border);
  background: var(--cg-surface);
}
.cg-scope-head { display: flex; align-items: center; justify-content: space-between; gap: 0.6rem; }
.cg-scope-list {
  margin: 0;
  padding-left: 1.1rem;
  display: flex;
  flex-direction: column;
  gap: 0.42rem;
  font-size: 0.88rem;
  line-height: 1.5;
  color: var(--cg-muted);
}
.cg-scope-list strong { color: var(--cg-ink); }
.cg-bar-list { display: flex; flex-direction: column; gap: 0.75rem; margin-top: 0.65rem; }
.cg-bar-item { display: flex; flex-direction: column; gap: 0.28rem; }
.cg-bar-head {
  display: flex;
  justify-content: space-between;
  align-items: baseline;
  gap: 0.5rem;
  font-size: 0.84rem;
  font-variant-numeric: tabular-nums;
}
.cg-bar-track {
  position: relative;
  height: 12px;
  border-radius: 999px;
  background: var(--cg-surface-alt);
  border: 1px solid var(--cg-border);
  overflow: hidden;
}
.cg-bar-fill { height: 100%; border-radius: 999px; }
.cg-bar-peri { background: var(--cg-peri-border); }
.cg-bar-lilac { background: var(--cg-lilac-border); }
.cg-svg-box { width: 100%; overflow-x: auto; margin-top: 0.6rem; }
.cg-svg-box svg { display: block; max-width: 100%; height: auto; }
.cg-footer {
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: center;
  gap: 0.5rem 1rem;
  padding: 0.75rem 1rem;
  border-radius: 12px;
  border: 1px solid var(--cg-border);
  background: var(--cg-surface-alt);
  font-size: 0.8rem;
  color: var(--cg-muted);
}
@media (prefers-reduced-motion: reduce) {
  [role="tab"] { transition: none; }
}
@media (forced-colors: active) {
  .cg-header, .cg-banner, .cg-kpi, .cg-panel, .cg-scope-card, .cg-table-wrap, .cg-pill {
    border: 1px solid CanvasText;
    background: Canvas;
    color: CanvasText;
  }
  [role="tab"][aria-selected="true"]::after { border-block-end-color: Highlight; }
}
"""
    header_html = mo.Html(
        f"""
        <style>{dashboard_css}</style>
        <header class="cg-header">
          <div class="cg-brand-row">
            <div class="cg-mark" aria-hidden="true">{svg_icon("dna", 22)}</div>
            <div class="cg-title-wrap">
              <div class="cg-title-line">
                <h1 class="cg-title">cellgemma-gate</h1>
                <span class="cg-pill cg-pill-peri">EvalOps Flight Recorder</span>
                <span class="cg-pill cg-pill-lilac">Apache 2.0</span>
                <span class="cg-pill cg-pill-sage">
                  {svg_icon("shield", 13)}<span>Research-Only Boundary</span>
                </span>
              </div>
              <p class="cg-subtitle">
                Contract Firewall, Quantization Auditor &amp; Flight Recorder for specialized open
                models. Case Study #1: <code>google/cellgemma-e4b</code> (Gemma Ecosystem).
                Reads cached telemetry from <code>cache/results_cache.json</code> with zero backend.
              </p>
            </div>
          </div>
          <div class="cg-header-badges">
            {prov_pill}
            {runtime_pill}
          </div>
        </header>
        """
    )

    if active_payload is None:
        banner_html = mo.Html(
            f"""
            <div class="cg-banner cg-banner-butter" role="status" aria-live="polite">
              <div class="cg-banner-main">
                {svg_icon("warn", 18)}
                <span>
                  <strong>No real GPU cache loaded yet.</strong> Synthetic or mocked
                  metrics are never placed in production cache. Run
                  <code>notebooks/CellGemma_Evaluation_Gate.ipynb</code> on Colab or
                  upload a validated JSON below.
                </span>
              </div>
            </div>
            """
        )
    else:
        banner_cls = "cg-banner cg-banner-sage" if is_generated else "cg-banner cg-banner-blush"
        banner_icon = "check" if is_generated else "fail"
        banner_html = mo.Html(
            f"""
            <div class="{banner_cls}" role="status" aria-live="polite">
              <div class="cg-banner-main">
                {svg_icon(banner_icon, 18)}
                <span>
                  <strong>Active source:</strong> <code>{esc(active_source)}</code>
                  · Model <code>{esc(prov.get("model_id", "google/cellgemma-e4b"))}</code>
                </span>
              </div>
              <div class="cg-banner-meta">
                <span>runs={len(runs_preview)}</span>
                <span>temp={esc(prov.get("temperature", "—"))}</span>
                <span>top_k={esc(prov.get("top_k", "—"))}</span>
                <span>top_p={esc(prov.get("top_p", "—"))}</span>
                <span>{esc(prov.get("timestamp_utc", ""))}</span>
              </div>
            </div>
            """
        )

    mo.vstack([header_html, banner_html, upload_widget])
    return (active_payload,)


@app.cell
def _(active_payload, esc, mo, svg_icon):
    runs_kpi = active_payload.get("runs", []) if isinstance(active_payload, dict) else []

    total_passed = sum(int(r.get("summary", {}).get("passed", 0)) for r in runs_kpi)
    total_warned = sum(int(r.get("summary", {}).get("warned", 0)) for r in runs_kpi)
    total_failed = sum(int(r.get("summary", {}).get("failed", 0)) for r in runs_kpi)

    decoders = sorted({str(r.get("decoder", "")) for r in runs_kpi if r.get("decoder")})
    seed_entries = [s for r in runs_kpi for s in r.get("seeds", [])]
    validities = [
        float(s["syntactic_validity_pct"])
        for s in seed_entries
        if s.get("syntactic_validity_pct") is not None
    ]
    latencies_ms = [float(s["latency_ms"]) for s in seed_entries if s.get("latency_ms") is not None]
    vrams_mb = [float(s["peak_vram_mb"]) for s in seed_entries if s.get("peak_vram_mb") is not None]

    top_base = (
        active_payload.get("baseline_comparison", {}) if isinstance(active_payload, dict) else {}
    )
    stage2_n = int(
        top_base.get(
            "stage2_numeric_runs",
            sum(
                1
                for r in runs_kpi
                if (r.get("baseline_comparison") or {}).get("stage2_numeric_available") is True
            ),
        )
    )
    mean_prior_pct = top_base.get("mean_prior_only_pct")
    if mean_prior_pct is None:
        pvr_vals = []
        for r in runs_kpi:
            pvr_obj = (r.get("baseline_comparison") or {}).get("prior_vs_residual")
            if isinstance(pvr_obj, dict) and "prior_only_pct" in pvr_obj:
                pvr_vals.append(float(pvr_obj["prior_only_pct"]))
        mean_prior_pct = round(sum(pvr_vals) / len(pvr_vals), 2) if pvr_vals else None

    mean_val_str = f"{sum(validities) / len(validities):.2f}%" if validities else "—"
    mean_lat_str = (
        f"{(sum(latencies_ms) / len(latencies_ms)) / 1000:.1f} s" if latencies_ms else "—"
    )
    peak_vram_str = f"{max(vrams_mb) / 1024:.2f} GB" if vrams_mb else "—"
    decoder_str = " · ".join(decoders) if decoders else "awaiting runs"
    stage2_sub = (
        f"Stage 2 numeric: {stage2_n}/{len(runs_kpi)} · Prior-only: {mean_prior_pct:.2f}%"
        if mean_prior_pct is not None
        else f"Stage 2 numeric: {stage2_n}/{len(runs_kpi)} · T4 4-bit"
    )

    mo.Html(
        f"""
        <section class="cg-kpi-grid" aria-label="Evaluation pulse summary">
          <article class="cg-kpi cg-kpi-peri">
            <div class="cg-kpi-label">
              {svg_icon("layers", 15)}<span>Evaluated Scenarios</span>
            </div>
            <div class="cg-kpi-val">{len(runs_kpi)}</div>
            <div class="cg-kpi-sub">Decoders: {esc(decoder_str)}</div>
          </article>
          <article class="cg-kpi cg-kpi-sage">
            <div class="cg-kpi-label">
              {svg_icon("shield", 15)}<span>Contract &amp; Safety Gates</span>
            </div>
            <div class="cg-kpi-val">{total_passed} PASS · {total_warned} WARN</div>
            <div class="cg-kpi-sub">{total_failed} FAIL across all scenarios</div>
          </article>
          <article class="cg-kpi cg-kpi-lilac">
            <div class="cg-kpi-label">
              {svg_icon("activity", 15)}<span>Mean Syntactic Validity</span>
            </div>
            <div class="cg-kpi-val">{esc(mean_val_str)}</div>
            <div class="cg-kpi-sub">{len(seed_entries)} measured seed runs</div>
          </article>
          <article class="cg-kpi cg-kpi-butter">
            <div class="cg-kpi-label">
              {svg_icon("clock", 15)}<span>Mean Latency / Peak VRAM</span>
            </div>
            <div class="cg-kpi-val">{esc(mean_lat_str)} / {esc(peak_vram_str)}</div>
            <div class="cg-kpi-sub">{esc(stage2_sub)}</div>
          </article>
        </section>
        """
    )
    return (runs_kpi,)


@app.cell
def _(mo, runs_kpi):
    scenario_options = ["All scenarios"] + [
        str(r.get("scenario_id", "")) for r in runs_kpi if r.get("scenario_id")
    ]
    scenario_filter = mo.ui.dropdown(
        options=scenario_options,
        value="All scenarios",
        label="Filter View B telemetry & gates by scenario",
    )
    return (scenario_filter,)


@app.cell
def _(active_payload, esc, mo, scenario_filter, status_pill, svg_icon):
    runs = active_payload.get("runs", []) if isinstance(active_payload, dict) else []
    selected_scenario = scenario_filter.value
    filtered_runs = (
        runs
        if not selected_scenario or selected_scenario == "All scenarios"
        else [r for r in runs if r.get("scenario_id") == selected_scenario]
    )

    def fmt_opt(val: object, suffix: str = "") -> str:
        if val is None or val == "":
            return "Pending Stage 2"
        return f"{val}{suffix}"

    def extract_target_rank(run_obj: dict) -> str:
        for gate in run_obj.get("gates", []):
            if gate.get("id") == "biology.top_k_target_visibility":
                measured = gate.get("measured", {})
                if isinstance(measured, dict) and measured.get("rank") is not None:
                    return f"#{int(measured['rank']):,}"
        return "—"

    baseline_table_rows = []
    for run in runs:
        base = run.get("baseline_comparison", {})
        pvr = base.get("prior_vs_residual") or {}
        tgt_audit = pvr.get("target_gene_audit") or {}
        rank_label = extract_target_rank(run)
        stage2_flag = base.get("stage2_numeric_available", False)
        nonzero = base.get("mean_delta_nonzero_genes")
        nonzero_str = f"{int(nonzero):,}" if isinstance(nonzero, int | float) else "—"
        sid_esc = esc(run.get("scenario_id", "—"))
        dec_esc = esc(run.get("decoder", "—"))
        tgt_esc = esc(run.get("target_gene", "—"))
        rank_esc = esc(rank_label)
        pear_esc = esc(fmt_opt(base.get("pearson_r_vs_mean_delta")))
        l2_esc = esc(fmt_opt(base.get("l2_ratio_vs_mean_delta"), "x"))
        res_l2_esc = esc(fmt_opt(base.get("residual_l2_norm")))
        prior_pct = pvr.get("prior_only_pct")
        prior_esc = f"{float(prior_pct):.2f}%" if prior_pct is not None else "Pending Stage 2"
        verdict_raw = tgt_audit.get("verdict")
        if verdict_raw == "RESIDUAL_ACTIVE":
            verdict_pill = '<span class="cg-pill cg-pill-sage">RESIDUAL_ACTIVE</span>'
        elif verdict_raw == "PRIOR_ONLY_ABSTAIN":
            verdict_pill = '<span class="cg-pill cg-pill-blush">PRIOR_ONLY_ABSTAIN</span>'
        else:
            verdict_pill = '<span class="cg-pill cg-pill-butter">STAGE 1 ONLY</span>'
        stage2_pill = status_pill("PASS" if stage2_flag else "WARN")

        baseline_table_rows.append(
            f"""
            <tr>
              <td data-label="Scenario"><code>{sid_esc}</code></td>
              <td data-label="Decoder">
                <span class="cg-pill cg-pill-peri">{dec_esc}</span>
              </td>
              <td data-label="Target (Rank)">
                <strong>{tgt_esc}</strong> <span class="cg-code">{rank_esc}</span>
              </td>
              <td data-label="Baseline Non-Zero" class="cg-num">{esc(nonzero_str)}</td>
              <td data-label="Stage 2 Numeric">{stage2_pill}</td>
              <td data-label="Pearson r" class="cg-num">{pear_esc}</td>
              <td data-label="L2 Ratio" class="cg-num">{l2_esc}</td>
              <td data-label="Residual L2" class="cg-num">{res_l2_esc}</td>
              <td data-label="Prior-Only %" class="cg-num">{esc(prior_esc)}</td>
              <td data-label="Target Signal">{verdict_pill}</td>
            </tr>
            """
        )

    empty_baseline_msg = (
        '<div class="cg-panel"><p class="cg-prose">'
        "Awaiting real GPU <code>cache/results_cache.json</code> runs.</p></div>"
    )
    baseline_table_html = (
        f"""
        <div tabindex="0" role="region" aria-labelledby="view-a-table-heading"
             class="cg-table-wrap">
          <table class="cg-table">
            <thead>
              <tr>
                <th>Scenario</th>
                <th>Decoder</th>
                <th>Target (Rank)</th>
                <th class="cg-num">Baseline Non-Zero</th>
                <th>Stage 2 Numeric</th>
                <th class="cg-num">Pearson r</th>
                <th class="cg-num">L2 Ratio</th>
                <th class="cg-num">Residual L2</th>
                <th class="cg-num">Prior-Only %</th>
                <th>Target Signal</th>
              </tr>
            </thead>
            <tbody>{"".join(baseline_table_rows)}</tbody>
          </table>
        </div>
        """
        if baseline_table_rows
        else empty_baseline_msg
    )

    sens_pairs = (
        active_payload.get("sensitivity_comparisons", [])
        if isinstance(active_payload, dict)
        else []
    )
    sens_rows = []
    for pair in sens_pairs:
        p_delta = pair.get("prior_only_pct_delta")
        p_delta_str = f"{float(p_delta):+.2f} pp" if p_delta is not None else "—"
        sens_rows.append(
            f"""
            <tr>
              <td data-label="Pair Group">
                <span class="cg-pill cg-pill-lilac">{esc(pair.get("pair_group", "—"))}</span>
              </td>
              <td data-label="Comparison">
                <code>{esc(pair.get("baseline_scenario_id", "—"))}</code> →
                <code>{esc(pair.get("variant_scenario_id", "—"))}</code>
              </td>
              <td data-label="Expected">{esc(pair.get("expected_direction", "—"))}</td>
              <td data-label="Signed Jaccard" class="cg-num">
                {float(pair.get("signed_jaccard", 0.0)):.4f}
              </td>
              <td data-label="Sign Flip %" class="cg-num">
                {float(pair.get("shared_gene_sign_flip_pct", 0.0)):.2f}%
              </td>
              <td data-label="Prior Δ" class="cg-num">{esc(p_delta_str)}</td>
              <td data-label="Status">{status_pill(pair.get("status", "UNKNOWN"))}</td>
              <td data-label="Finding">{esc(pair.get("finding", ""))}</td>
            </tr>
            """
        )

    sensitivity_html = (
        f"""
        <div tabindex="0" role="region" aria-labelledby="sensitivity-heading"
             class="cg-table-wrap">
          <table class="cg-table">
            <thead>
              <tr>
                <th>Pair Group</th>
                <th>Baseline → Variant</th>
                <th>Expected</th>
                <th class="cg-num">Signed Jaccard</th>
                <th class="cg-num">Sign Flip %</th>
                <th class="cg-num">Prior Δ</th>
                <th>Status</th>
                <th>Finding</th>
              </tr>
            </thead>
            <tbody>{"".join(sens_rows)}</tbody>
          </table>
        </div>
        """
        if sens_rows
        else """
        <div class="cg-banner cg-banner-butter">
          <div class="cg-banner-main">
            <span>
              <strong>Ready for Colab Sensitivity Run:</strong> Re-run
              <code>notebooks/CellGemma_Evaluation_Gate.ipynb</code> with
              <code>EVAL_PROFILE="sensitivity"</code> to populate the 4 counterfactual pairs
              (<code>smiles_invariance</code>, <code>dose_contrast</code>,
              <code>drug_contrast</code> with <code>NF1 #109</code>, and
              <code>gene_contrast</code> with <code>GAPDH #60</code>).
            </span>
          </div>
        </div>
        """
    )

    truncation_svg = """
    <div class="cg-svg-box">
      <svg viewBox="0 0 760 170" role="img"
           aria-label="Top-1,000 Source gene visibility window from rank 1 to 2,500">
        <rect x="24" y="54" width="284.8" height="34" rx="8"
              fill="var(--cg-sage-bg)" stroke="var(--cg-sage-border)" stroke-width="1.5"/>
        <rect x="308.8" y="54" width="427.2" height="34" rx="8"
              fill="var(--cg-blush-bg)" stroke="var(--cg-blush-border)" stroke-width="1.5"/>
        <line x1="308.8" y1="36" x2="308.8" y2="106"
              stroke="var(--cg-blush-ink)" stroke-width="2" stroke-dasharray="4 3"/>
        <text x="308.8" y="26" text-anchor="middle"
              fill="var(--cg-blush-ink)" font-size="11.5" font-weight="700">
          Top-1,000 cutoff
        </text>
        <text x="166" y="75" text-anchor="middle"
              fill="var(--cg-sage-ink)" font-size="11.5" font-weight="600">
          Visible in Source: (#1–#1,000)
        </text>
        <text x="522" y="75" text-anchor="middle"
              fill="var(--cg-blush-ink)" font-size="11.5" font-weight="600">
          Silently dropped from Source: (&gt; #1,000)
        </text>

        <circle cx="55" cy="71" r="6" fill="var(--cg-sage-ink)"/>
        <line x1="55" y1="77" x2="55" y2="122" stroke="var(--cg-sage-ink)" stroke-width="1.5"/>
        <text x="55" y="138" text-anchor="middle"
              fill="var(--cg-ink)" font-size="11.5" font-weight="700">NF1 (#109)</text>
        <text x="55" y="154" text-anchor="middle"
              fill="var(--cg-sage-ink)" font-size="10.5">PASS · tahoe</text>

        <circle cx="384.8" cy="71" r="6" fill="var(--cg-butter-ink)"/>
        <line x1="384.8" y1="77" x2="384.8" y2="122"
              stroke="var(--cg-butter-ink)" stroke-width="1.5"/>
        <text x="384.8" y="138" text-anchor="middle"
              fill="var(--cg-ink)" font-size="11.5" font-weight="700">MYC (#1,267)</text>
        <text x="384.8" y="154" text-anchor="middle"
              fill="var(--cg-butter-ink)" font-size="10.5">WARN · k562</text>

        <circle cx="611.2" cy="71" r="6" fill="var(--cg-blush-ink)"/>
        <line x1="611.2" y1="77" x2="611.2" y2="122"
              stroke="var(--cg-blush-ink)" stroke-width="1.5"/>
        <text x="611.2" y="138" text-anchor="middle"
              fill="var(--cg-ink)" font-size="11.5" font-weight="700">EGFR (#2,062)</text>
        <text x="611.2" y="154" text-anchor="middle"
              fill="var(--cg-blush-ink)" font-size="10.5">WARN · tahoe</text>
      </svg>
    </div>
    """

    view_a = mo.Html(
        f"""
        <div class="cg-section">
          <div class="cg-panel">
            <h2 id="view-a-table-heading" class="cg-h2">
              View A: Mean-Shift Baseline vs. Residual Shifts
            </h2>
            <p class="cg-prose">
              Every CellGemma prediction is paired against <code>mean_delta_global.json</code>
              (<code>max(0, ctrl_expr + mean_delta_global)</code>). Stage 1 Colab 4-bit token
              runs record baseline pairing (<code>19,491</code> non-zero genes in
              <code>tahoe</code>, <code>16,528</code> in <code>k562</code>) while numeric
              Stage 2 decoder deltas await full <code>BF16</code> decoder evaluation.
            </p>
          </div>

          <div class="cg-panel">
            <h3 class="cg-h3">
              Top-1,000 <code>Source:</code> Window Visibility (Controls Sample Rank)
            </h3>
            <p class="cg-prose">
              CellGemma ranks expressed genes descending by expression and keeps only the top
              1,000 in <code>Source:</code>. Lowly expressed targets fall outside the prompt
              window before generation starts.
            </p>
            {truncation_svg}
          </div>

          {baseline_table_html}

          <div class="cg-panel">
            <h3 id="sensitivity-heading" class="cg-h3">
              Counterfactual Input Sensitivity &amp; Equivalency Pairs
            </h3>
            <p class="cg-prose">
              Tests whether CellGemma responds selectively to real perturbation changes
              (<code>dose_contrast</code>, <code>drug_contrast</code>, <code>gene_contrast</code>)
              while holding invariance on chemically identical inputs
              (<code>smiles_invariance</code>: Kekulé vs. aromatic Panobinostat).
            </p>
            <div style="margin-top: 0.65rem;">{sensitivity_html}</div>
          </div>
        </div>
        """
    )

    jaccard_bars = []
    for idx, run in enumerate(filtered_runs):
        stab = run.get("stability", {})
        jac = stab.get("pairwise_jaccard_mean")
        lat_s = (
            float(stab["mean_latency_ms"]) / 1000
            if stab.get("mean_latency_ms") is not None
            else None
        )
        val_pct = stab.get("mean_syntactic_validity_pct")
        pct_width = max(0.0, min(100.0, float(jac) * 100.0)) if jac is not None else 0.0
        bar_cls = "cg-bar-peri" if idx % 2 == 0 else "cg-bar-lilac"
        jac_str = f"{float(jac):.4f}" if jac is not None else "—"
        lat_str = f"{lat_s:.1f} s" if lat_s is not None else "—"
        val_str = f"{float(val_pct):.2f}%" if val_pct is not None else "—"
        jaccard_bars.append(
            f"""
            <div class="cg-bar-item">
              <div class="cg-bar-head">
                <span><code>{esc(run.get("scenario_id", "—"))}</code></span>
                <span>
                  <strong>Jaccard {esc(jac_str)}</strong> · {esc(val_str)} valid · {esc(lat_str)}
                </span>
              </div>
              <div class="cg-bar-track" role="progressbar"
                   aria-valuenow="{pct_width:.1f}" aria-valuemin="0" aria-valuemax="100">
                <div class="cg-bar-fill {bar_cls}" style="width: {pct_width:.1f}%;"></div>
              </div>
            </div>
            """
        )

    seed_rows = []
    for run in filtered_runs:
        sid = run.get("scenario_id", "—")
        for seed in run.get("seeds", []):
            lat_s = (
                f"{float(seed['latency_ms']) / 1000:.1f} s"
                if seed.get("latency_ms") is not None
                else "—"
            )
            vram_gb = (
                f"{float(seed['peak_vram_mb']) / 1024:.2f} GB"
                if seed.get("peak_vram_mb") is not None
                else "—"
            )
            up_c = esc(seed.get("up_count", "—"))
            down_c = esc(seed.get("down_count", "—"))
            val_c = esc(seed.get("syntactic_validity_pct", "—"))
            inv_c = esc(seed.get("invalid_token_count", "—"))
            tok_c = esc(seed.get("tokens_generated", "—"))
            cap_badge = (
                ' <span class="cg-pill cg-pill-butter">cap</span>'
                if seed.get("hit_max_tokens")
                else ""
            )
            seed_rows.append(
                f"""
                <tr>
                  <td data-label="Scenario"><code>{esc(sid)}</code></td>
                  <td data-label="Seed" class="cg-num">{esc(seed.get("seed", "—"))}</td>
                  <td data-label="Up / Down" class="cg-num">+{up_c} / -{down_c}</td>
                  <td data-label="Tokens" class="cg-num">{tok_c}{cap_badge}</td>
                  <td data-label="Validity" class="cg-num">{val_c}%</td>
                  <td data-label="Invalid Tokens" class="cg-num">{inv_c}</td>
                  <td data-label="Latency" class="cg-num">{esc(lat_s)}</td>
                  <td data-label="Peak VRAM" class="cg-num">{esc(vram_gb)}</td>
                </tr>
                """
            )

    gate_rows = []
    for run in filtered_runs:
        sid = run.get("scenario_id", "—")
        for gate in run.get("gates", []):
            measured = gate.get("measured")
            if isinstance(measured, dict):
                measured_str = ", ".join(f"{k}={v}" for k, v in measured.items())
            else:
                measured_str = str(measured)
            rem = gate.get("remediation", "") or "No action required."
            gate_rows.append(
                f"""
                <tr>
                  <td data-label="Scenario"><code>{esc(sid)}</code></td>
                  <td data-label="Gate"><code>{esc(gate.get("id", "—"))}</code></td>
                  <td data-label="Category">
                    <span class="cg-pill cg-pill-peri">{esc(gate.get("category", "—"))}</span>
                  </td>
                  <td data-label="Status">{status_pill(gate.get("status", "UNKNOWN"))}</td>
                  <td data-label="Measured"><code>{esc(measured_str)}</code></td>
                  <td data-label="Threshold"><code>{esc(gate.get("threshold", "—"))}</code></td>
                  <td data-label="Remediation">{esc(rem)}</td>
                </tr>
                """
            )

    seed_table_html = (
        f"""
        <div tabindex="0" role="region" aria-label="Per-seed generation telemetry"
             class="cg-table-wrap">
          <table class="cg-table">
            <thead>
              <tr>
                <th>Scenario</th>
                <th class="cg-num">Seed</th>
                <th class="cg-num">Up / Down</th>
                <th class="cg-num">Tokens</th>
                <th class="cg-num">Validity</th>
                <th class="cg-num">Invalid</th>
                <th class="cg-num">Latency</th>
                <th class="cg-num">Peak VRAM</th>
              </tr>
            </thead>
            <tbody>{"".join(seed_rows)}</tbody>
          </table>
        </div>
        """
        if seed_rows
        else '<p class="cg-prose">No multi-seed GPU runs loaded yet.</p>'
    )

    gate_table_html = (
        f"""
        <div tabindex="0" role="region" aria-labelledby="gates-heading" class="cg-table-wrap">
          <table class="cg-table">
            <thead>
              <tr>
                <th>Scenario</th>
                <th>Gate ID</th>
                <th>Category</th>
                <th>Status</th>
                <th>Measured</th>
                <th>Threshold</th>
                <th>Remediation</th>
              </tr>
            </thead>
            <tbody>{"".join(gate_rows)}</tbody>
          </table>
        </div>
        """
        if gate_rows
        else '<p class="cg-prose">No gate records loaded yet.</p>'
    )

    jaccard_content = (
        "".join(jaccard_bars)
        if jaccard_bars
        else '<p class="cg-prose">No stability records yet.</p>'
    )
    view_b_html = mo.Html(
        f"""
        <div class="cg-section">
          <div class="cg-panel">
            <h2 class="cg-h2">
              View B: Stochastic Seed Stability (<code>temperature=0.7</code>) &amp; Gate Results
            </h2>
            <p class="cg-prose">
              Published community reference points verified in <code>ARCHITECTURE.md</code>:
              <code>Q4_K_M</code> cuts disk footprint by 56.1% (<code>15.48 GB → 6.80 GB</code>)
              with <code>-10.50 pp</code> accuracy loss; stock GGUF marks ~20K added genes as
              <code>NORMAL</code> instead of <code>USER_DEFINED</code>.
            </p>
          </div>

          <div class="cg-viz-grid">
            <div class="cg-panel">
              <h3 class="cg-h3">Pairwise Jaccard Overlap Across Seeds (42 / 43 / 44)</h3>
              <p class="cg-prose">
                Higher overlap indicates more reproducible gene sets under stochastic sampling.
              </p>
              <div class="cg-bar-list">{jaccard_content}</div>
            </div>

            <div class="cg-panel">
              <h3 class="cg-h3">Per-Seed Telemetry</h3>
              <p class="cg-prose">
                Measured Colab T4 outputs (<code>tokens_generated</code>, syntax validity, VRAM).
              </p>
              <div style="margin-top: 0.65rem;">{seed_table_html}</div>
            </div>
          </div>

          <div class="cg-panel">
            <h3 id="gates-heading" class="cg-h3">Recorded Contract &amp; Decoder Gates</h3>
            <div style="margin-top: 0.65rem;">{gate_table_html}</div>
          </div>
        </div>
        """
    )

    view_b = mo.vstack([scenario_filter, view_b_html])

    view_c = mo.Html(
        f"""
        <div class="cg-section">
          <div class="cg-panel">
            <h2 class="cg-h2">View C: Limitations &amp; Scope Card</h2>
            <p class="cg-prose">
              Transferable contract-firewall guardrails demonstrated on
              <code>google/cellgemma-e4b</code>: input window verification, strict prompt
              wrapping, downstream decoder guards, and active regulatory boundaries.
            </p>
          </div>

          <div class="cg-cards-grid">
            <article class="cg-scope-card">
              <div class="cg-scope-head">
                <h3 class="cg-h3">Top-1,000 <code>Source:</code> Truncation</h3>
                <span class="cg-pill cg-pill-butter">
                  {svg_icon("warn", 13)}<span>Biology</span>
                </span>
              </div>
              <ul class="cg-scope-list">
                <li>
                  Verified on official <code>controls_sample.json</code>
                  (<code>tahoe cell_idx=0</code>, 7,723 expressed genes).
                </li>
                <li>
                  <strong>NF1</strong> ranks <code>#109</code> (inside Top-1,000 prompt window).
                </li>
                <li>
                  <strong>MYC</strong> ranks <code>#1,267</code> in <code>k562</code>
                  (truncated from <code>Source:</code>).
                </li>
                <li>
                  <strong>EGFR</strong> ranks <code>#2,062</code> (silently dropped;
                  <code>#1,835</code> in <code>cellgemma-measured</code>).
                </li>
              </ul>
            </article>

            <article class="cg-scope-card">
              <div class="cg-scope-head">
                <h3 class="cg-h3">Non-Conversational Contract</h3>
                <span class="cg-pill cg-pill-sage">
                  {svg_icon("check", 13)}<span>Enforced</span>
                </span>
              </div>
              <ul class="cg-scope-list">
                <li>
                  Requires verbatim preamble and exact 5-section order (<code>Source:</code>,
                  <code>Mean Global prediction:</code>, <code>Target:</code>).
                </li>
                <li>
                  Enforces Gemma 4 <code>&lt;turn|&gt;</code> wrapper with
                  <code>add_special_tokens=False</code> or raw <code>/completion</code>.
                </li>
                <li>
                  Blocks <code>/v1/chat/completions</code>, system prompts, and
                  <code>&lt;|think|&gt;</code> tokens.
                </li>
              </ul>
            </article>

            <article class="cg-scope-card">
              <div class="cg-scope-head">
                <h3 class="cg-h3">Stage 2 Decoder &amp; Quantization</h3>
                <span class="cg-pill cg-pill-peri">
                  {svg_icon("layers", 13)}<span>v1.0 Scope</span>
                </span>
              </div>
              <ul class="cg-scope-list">
                <li>
                  Allows only <code>tahoe</code> and <code>k562</code> pseudobulk decoders;
                  blocks bulk RNA-seq transfer.
                </li>
                <li>
                  Blocks truncated prefixes missing original total
                  <code>up_count</code> / <code>down_count</code>.
                </li>
                <li>
                  Flags <code>bnb-4bit</code> as unbenchmarked against <code>BF16</code>
                  reference and blocks PLE quantization.
                </li>
              </ul>
            </article>

            <article class="cg-scope-card">
              <div class="cg-scope-head">
                <h3 class="cg-h3">FDA Jan 2026 CDS Boundary</h3>
                <span class="cg-pill cg-pill-blush">
                  {svg_icon("shield", 13)}<span>Strict</span>
                </span>
              </div>
              <ul class="cg-scope-list">
                <li>
                  Strictly <strong>Preclinical / Research Only</strong>; never clinical
                  decision support or dosing advice.
                </li>
                <li>
                  <code>safety_gate.py</code> actively blocks <code>.vcf</code>,
                  <code>.fastq</code>, <code>.bam</code>, <code>.cram</code>,
                  <code>.gvcf</code>, <code>.sam</code>, <code>.bcf</code>.
                </li>
                <li>
                  Rejects any path outside <code>sandbox_data/</code>, PHI, and clinical
                  or patient-identifiable text.
                </li>
              </ul>
            </article>
          </div>
        </div>
        """
    )

    tabs = mo.ui.tabs(
        {
            "View A: Baseline vs Residual": view_a,
            "View B: Seed Stability & Gates": view_b,
            "View C: Limitations & Scope": view_c,
        }
    )

    footer = mo.Html(
        """
        <footer class="cg-footer">
          <span>
            <strong>cellgemma-gate</strong> · EvalOps &amp; Contract Firewall (Case Study:
            google/cellgemma-e4b) · Apache 2.0
          </span>
          <span>
            Static Marimo WASM ($0/month) · Research-Only Boundary · Zero Backend / Zero PHI
          </span>
        </footer>
        """
    )

    mo.vstack([tabs, footer])
    return


if __name__ == "__main__":
    app.run()
