"""Web scraping and Wikipedia enrichment helpers for CompanyLens."""

from __future__ import annotations

import asyncio
from datetime import date, datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
from typing import Dict, List, Optional
from urllib.parse import quote, urlparse

from bs4 import BeautifulSoup
import httpx

import config
import progress

_USER_AGENT = "CompanyLens/1.0 (https://github.com/companylens; research-bot)"
_SKIP_EXTENSIONS = (".pdf", ".zip", ".png", ".jpg", ".jpeg", ".gif", ".mp4", ".svg")
_SKIP_HOSTS = (
    "linkedin.com",
    "www.linkedin.com",
    "in.linkedin.com",
    "zoominfo.com",
    "www.zoominfo.com",
    "facebook.com",
    "www.facebook.com",
    "instagram.com",
    "twitter.com",
    "x.com",
    "glassdoor.com",
    "www.glassdoor.com",
)


def _pages_cache_dir() -> Path:
    return config.CACHE_DIR / "pages"


def _page_cache_path(url: str) -> Path:
    digest = hashlib.sha256(url.strip().encode("utf-8")).hexdigest()[:24]
    return _pages_cache_dir() / f"{digest}.json"


def _read_page_cache(url: str) -> Optional[str]:
    path = _page_cache_path(url)
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        cached_at_str = payload.get("cached_at")
        if cached_at_str and config.CACHE_TTL_HOURS > 0:
            cached_at = datetime.fromisoformat(cached_at_str)
            if datetime.now(timezone.utc) - cached_at > timedelta(hours=config.CACHE_TTL_HOURS):
                return None
        text = payload.get("text")
        if isinstance(text, str):
            return text
    except Exception:
        return None
    return None


def _write_page_cache(url: str, text: str) -> None:
    try:
        cache_dir = _pages_cache_dir()
        cache_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "url": url,
            "cached_at": datetime.now(timezone.utc).isoformat(),
            "text": text,
        }
        _page_cache_path(url).write_text(
            json.dumps(payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
    except Exception:
        pass


def _clean_whitespace(text: str) -> str:
    return " ".join((text or "").split())


def _truncate_text(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[: max(0, limit - 3)].rstrip() + "..."


def _should_skip_url(url: str) -> bool:
    clean = (url or "").strip()
    if not clean.startswith(("http://", "https://")):
        return True
    if clean.lower().split("?")[0].endswith(_SKIP_EXTENSIONS):
        return True
    host = (urlparse(clean).hostname or "").lower()
    return any(host == blocked or host.endswith("." + blocked) for blocked in _SKIP_HOSTS)


def _fetch_html(url: str) -> Optional[str]:
    """Fetch HTML using curl_cffi (Chrome TLS impersonation) with fast timeout."""
    timeout = config.SCRAPE_TIMEOUT_SECONDS
    try:
        from curl_cffi import requests as cf_requests

        resp = cf_requests.get(
            url,
            impersonate="chrome",
            timeout=timeout,
            allow_redirects=True,
        )
        if resp.status_code == 200 and "html" in (resp.headers.get("content-type") or "").lower():
            return resp.text
        return None
    except Exception:
        pass

    try:
        with httpx.Client(
            follow_redirects=True,
            timeout=timeout,
            headers={"User-Agent": _USER_AGENT, "Accept-Language": "en-US,en;q=0.9"},
        ) as client:
            resp = client.get(url)
            if resp.status_code == 200 and "html" in (resp.headers.get("content-type") or "").lower():
                return resp.text
    except Exception:
        pass

    return None


def extract_readable_text(html: str, max_chars: int = config.MAX_PAGE_CHARS) -> str:
    """Extract structured facts (Wikipedia infoboxes, meta descriptions, article text) from HTML."""
    if not html:
        return ""

    try:
        soup = BeautifulSoup(html, "lxml")
    except Exception:
        soup = BeautifulSoup(html, "html.parser")

    parts: List[str] = []

    meta_desc = soup.find("meta", attrs={"name": "description"}) or soup.find(
        "meta", attrs={"property": "og:description"}
    )
    if meta_desc and meta_desc.get("content"):
        desc = _clean_whitespace(str(meta_desc.get("content")))
        if desc:
            parts.append(f"Summary: {desc}")

    infobox = soup.select_one("table.infobox")
    if infobox is not None:
        info_lines: List[str] = []
        for row in infobox.select("tr"):
            th = row.find("th")
            td = row.find("td")
            if th and td:
                key = _clean_whitespace(th.get_text(" ", strip=True))
                val = _clean_whitespace(td.get_text(", ", strip=True))
                if key and val:
                    info_lines.append(f"{key}: {val}")
        if info_lines:
            parts.append("Infobox: " + " | ".join(info_lines[:16]))

    for tag in soup(["script", "style", "noscript", "svg", "nav", "footer", "aside", "header", "form"]):
        tag.decompose()

    main_node = soup.find("article") or soup.find("main") or soup.find(id="mw-content-text") or soup.body or soup
    seen_lines = set()
    body_chunks: List[str] = []
    for elem in main_node.find_all(["h1", "h2", "h3", "p", "li"]):
        line = _clean_whitespace(elem.get_text(" ", strip=True))
        if len(line) < 25 or line in seen_lines:
            continue
        seen_lines.add(line)
        body_chunks.append(line)
        if sum(len(c) for c in body_chunks) >= max_chars:
            break

    if body_chunks:
        parts.append("\n".join(body_chunks))

    combined = "\n".join(parts).strip()
    return _truncate_text(combined, max_chars)


def fetch_page_text(
    url: str,
    max_chars: int = config.MAX_PAGE_CHARS,
    use_cache: bool = True,
) -> str:
    """Fetch and extract clean text from a web page, using disk cache."""
    clean_url = (url or "").strip()
    if _should_skip_url(clean_url):
        return ""

    if use_cache:
        cached = _read_page_cache(clean_url)
        if cached is not None:
            return _truncate_text(cached, max_chars)

    html = _fetch_html(clean_url)
    if not html:
        return ""

    text = extract_readable_text(html, max_chars=max_chars)
    if text and use_cache:
        _write_page_cache(clean_url, text)
    return text


def fetch_wikipedia_result(company_name: str, use_cache: bool = True) -> Optional[Dict[str, str]]:
    """Query Wikipedia's search API for the company and scrape its full summary + infobox."""
    query = company_name.strip()
    if not query:
        return None

    try:
        with httpx.Client(
            timeout=config.SCRAPE_TIMEOUT_SECONDS,
            headers={"User-Agent": _USER_AGENT},
        ) as client:
            sr_query = query if len(query.split()) >= 2 else f"{query} company"
            resp = client.get(
                "https://en.wikipedia.org/w/api.php",
                params={
                    "action": "query",
                    "list": "search",
                    "srsearch": sr_query,
                    "srlimit": 5,
                    "format": "json",
                },
            )
            if resp.status_code != 200:
                return None
            hits = resp.json().get("query", {}).get("search", [])
            if not hits:
                return None

            q_lower = query.lower()
            q_words = [w for w in q_lower.split() if len(w) > 2]

            def _score_hit(hit: Dict[str, str]) -> int:
                t_lower = (hit.get("title") or "").lower()
                s_text = BeautifulSoup(hit.get("snippet") or "", "html.parser").get_text(" ", strip=True).lower()
                score = 0
                if t_lower == q_lower:
                    score += 100
                if q_lower in t_lower:
                    score += 50
                if q_lower in s_text:
                    score += 40
                score += sum(5 for w in q_words if w in t_lower)
                score += sum(2 for w in q_words if w in s_text)
                return score

            chosen = max(hits, key=_score_hit)

            title = chosen.get("title", "").strip()
            if not title:
                return None
            wiki_url = f"https://en.wikipedia.org/wiki/{quote(title.replace(' ', '_'))}"
            page_text = fetch_page_text(wiki_url, max_chars=config.MAX_PAGE_CHARS, use_cache=use_cache)
            raw_snippet = BeautifulSoup(chosen.get("snippet") or "", "html.parser").get_text(" ", strip=True)
            snippet = _truncate_text(_clean_whitespace(raw_snippet), config.MAX_SNIPPET_CHARS)
            if not page_text and not snippet:
                return None
            progress.log("scrape", f"Wikipedia hit: {title}")
            return {
                "title": f"{title} - Wikipedia",
                "url": wiki_url,
                "snippet": snippet or _truncate_text(page_text, config.MAX_SNIPPET_CHARS),
                "page_text": page_text,
                "accessed": date.today().isoformat(),
            }
    except Exception:
        return None


async def afetch_wikipedia_result(company_name: str, use_cache: bool = True) -> Optional[Dict[str, str]]:
    """Async wrapper for fetch_wikipedia_result()."""
    return await asyncio.to_thread(fetch_wikipedia_result, company_name, use_cache=use_cache)


async def enrich_results(
    results: List[Dict[str, str]],
    max_pages: int = config.MAX_SCRAPE_PAGES_PER_AGENT,
    use_cache: bool = True,
) -> List[Dict[str, str]]:
    """Scrape full readable page text for the top search results concurrently."""
    if not results or max_pages <= 0:
        return results

    sem = asyncio.Semaphore(6)
    enriched = [dict(item) for item in results]

    async def _scrape_item(item: Dict[str, str]) -> None:
        url = item.get("url", "")
        if item.get("page_text") or _should_skip_url(url):
            return
        async with sem:
            text = await asyncio.to_thread(
                fetch_page_text,
                url,
                max_chars=config.MAX_PAGE_CHARS,
                use_cache=use_cache,
            )
            if text:
                item["page_text"] = text

    targets = [
        item for item in enriched
        if not item.get("page_text") and not _should_skip_url(item.get("url", ""))
    ][:max_pages]

    if targets:
        progress.log("scrape", f"Enriching {len(targets)} page(s)...")
        await asyncio.gather(*[_scrape_item(item) for item in targets], return_exceptions=True)

    return enriched
