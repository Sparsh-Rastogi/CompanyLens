"""Deterministic static-site renderer.

Copies site_template/ into output/<company-slug>/, writes window.COMPANY = {...}
into data.js (so opening index.html directly via file:// works everywhere), and
maintains an output/index.html landing page listing all generated reports.
"""

from __future__ import annotations

import json
from pathlib import Path
import re
import shutil
from typing import Any, Dict, List

import config
from schema import Report


def slugify(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    return slug or "company"


def _write_landing_page(output_root: Path) -> None:
    """Scan output/*/data.js and generate output/index.html listing all reports."""
    entries: List[Dict[str, Any]] = []
    if output_root.exists():
        for child in sorted(output_root.iterdir()):
            if not child.is_dir():
                continue
            data_js = child / "data.js"
            if not data_js.exists():
                continue
            raw = data_js.read_text(encoding="utf-8")
            prefix = "window.COMPANY = "
            if raw.startswith(prefix):
                json_part = raw[len(prefix) :].rstrip().rstrip(";")
                try:
                    payload = json.loads(json_part)
                    entity = payload.get("entity", {})
                    financials = payload.get("financials") or {}
                    entries.append(
                        {
                            "slug": child.name,
                            "name": entity.get("name", child.name),
                            "description": entity.get("description", ""),
                            "ticker": financials.get("ticker") or entity.get("ticker"),
                            "is_public": bool(financials.get("is_public")),
                            "generated_on": payload.get("generated_on", ""),
                        }
                    )
                except Exception:
                    continue

    cards_html = ""
    if entries:
        cards = []
        for item in entries:
            import html

            slug_esc = html.escape(item["slug"])
            name_esc = html.escape(item["name"])
            desc_esc = html.escape(item["description"])
            gen_esc = html.escape(item["generated_on"])
            badge = (
                f'<span class="badge public">{html.escape(item["ticker"])}</span>'
                if item.get("ticker")
                else '<span class="badge private">Private</span>'
            )
            cards.append(
                f"""
                <a class="card" href="{slug_esc}/index.html">
                    <div class="card-top">
                        <h2>{name_esc}</h2>
                        {badge}
                    </div>
                    <p>{desc_esc}</p>
                    <div class="meta">Generated on {gen_esc}</div>
                </a>
                """.strip()
            )
        cards_html = "\n".join(cards)
    else:
        cards_html = '<p class="empty">No reports generated yet. Run <code>python main.py "Razorpay"</code>.</p>'

    landing_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>CompanyLens Reports</title>
  <style>
    :root {{
      --bg: #f5f7fa;
      --surface: #ffffff;
      --text: #0f172a;
      --muted: #64748b;
      --border: #e2e8f0;
      --accent: #0f766e;
      --badge-pub-bg: #ccfbf1;
      --badge-pub-fg: #0f766e;
      --badge-priv-bg: #f1f5f9;
      --badge-priv-fg: #334155;
    }}
    @media (prefers-color-scheme: dark) {{
      :root {{
        --bg: #0b0f17;
        --surface: #121826;
        --text: #f8fafc;
        --muted: #94a3b8;
        --border: #1e293b;
        --accent: #2dd4bf;
        --badge-pub-bg: rgba(45, 212, 191, 0.14);
        --badge-pub-fg: #5eead4;
        --badge-priv-bg: #1e293b;
        --badge-priv-fg: #cbd5e1;
      }}
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.5;
    }}
    .container {{
      max-width: 960px;
      margin: 0 auto;
      padding: 40px 20px 64px;
    }}
    header {{
      margin-bottom: 32px;
      border-bottom: 1px solid var(--border);
      padding-bottom: 16px;
    }}
    h1 {{ margin: 0 0 6px; font-size: 2rem; }}
    .subtitle {{ color: var(--muted); margin: 0; }}
    .grid {{
      display: grid;
      grid-template-columns: repeat(auto-fill, minmax(280px, 1fr));
      gap: 16px;
    }}
    .card {{
      display: flex;
      flex-direction: column;
      gap: 10px;
      padding: 18px;
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 12px;
      text-decoration: none;
      color: inherit;
      transition: border-color 0.15s ease, transform 0.15s ease;
    }}
    .card:hover {{
      border-color: var(--accent);
      transform: translateY(-2px);
    }}
    .card-top {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 8px;
    }}
    .card h2 {{ margin: 0; font-size: 1.15rem; }}
    .card p {{ margin: 0; color: var(--muted); font-size: 0.95rem; flex: 1; }}
    .meta {{ font-size: 0.8rem; color: var(--muted); }}
    .badge {{
      font-size: 0.75rem;
      font-weight: 600;
      padding: 2px 8px;
      border-radius: 999px;
      white-space: nowrap;
    }}
    .badge.public {{ background: var(--badge-pub-bg); color: var(--badge-pub-fg); }}
    .badge.private {{ background: var(--badge-priv-bg); color: var(--badge-priv-fg); }}
  </style>
</head>
<body>
  <div class="container">
    <header>
      <h1>CompanyLens Reports</h1>
      <p class="subtitle">AI-researched, source-grounded company snapshots.</p>
    </header>
    <main class="grid">
      {cards_html}
    </main>
  </div>
</body>
</html>
"""
    (output_root / "index.html").write_text(landing_html, encoding="utf-8")


def write(report: Report, output_root: Path | None = None) -> Path:
    """Write static site files and data.js for a Report. Returns path to index.html."""
    out_root = output_root or config.OUTPUT_DIR
    slug = slugify(report.entity.name)
    target_dir = out_root / slug
    target_dir.mkdir(parents=True, exist_ok=True)

    # Copy fixed frontend template files
    for filename in ("index.html", "style.css", "app.js"):
        src = config.SITE_TEMPLATE_DIR / filename
        if not src.exists():
            raise FileNotFoundError(f"Missing template file: {src}")
        shutil.copy2(src, target_dir / filename)

    # Serialize Report cleanly (HttpUrl -> str via mode="json")
    payload = report.model_dump(mode="json")
    js_content = f"window.COMPANY = {json.dumps(payload, indent=2, ensure_ascii=False)};\n"
    (target_dir / "data.js").write_text(js_content, encoding="utf-8")

    _write_landing_page(out_root)
    return target_dir / "index.html"
