"""Web search helper using Tavily + DuckDuckGo (ddgs) fallback, throttling, caching, and page enrichment."""

from __future__ import annotations

import asyncio
from datetime import date, datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Set

import config
import progress
import scraper

_search_semaphore: Optional[asyncio.Semaphore] = None


def _get_search_semaphore() -> asyncio.Semaphore:
    global _search_semaphore
    if _search_semaphore is None:
        _search_semaphore = asyncio.Semaphore(config.MAX_CONCURRENT_SEARCHES)
    return _search_semaphore


def _today_iso() -> str:
    return date.today().isoformat()


def _truncate(text: str, limit: int = config.MAX_SNIPPET_CHARS) -> str:
    cleaned = " ".join((text or "").split())
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[: max(0, limit - 3)].rstrip() + "..."


def _clean_title(title: str, fallback_url: str) -> str:
    return _truncate(title or fallback_url, limit=110)


def _cache_path(query: str, max_results: int, topic: str, timelimit: Optional[str]) -> Path:
    key_raw = json.dumps(
        {
            "query": query.strip().lower(),
            "max_results": max_results,
            "topic": topic,
            "timelimit": timelimit,
        },
        sort_keys=True,
    )
    digest = hashlib.sha256(key_raw.encode("utf-8")).hexdigest()[:24]
    return config.CACHE_DIR / f"{digest}.json"


def _read_cache(path: Path) -> Optional[List[Dict[str, str]]]:
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        cached_at_str = payload.get("cached_at")
        if cached_at_str and config.CACHE_TTL_HOURS > 0:
            cached_at = datetime.fromisoformat(cached_at_str)
            if datetime.now(timezone.utc) - cached_at > timedelta(hours=config.CACHE_TTL_HOURS):
                return None
        results = payload.get("results")
        if isinstance(results, list) and len(results) > 0:
            return results
    except Exception:
        return None
    return None


def _write_cache(path: Path, query: str, results: List[Dict[str, str]]) -> None:
    try:
        config.CACHE_DIR.mkdir(parents=True, exist_ok=True)
        payload = {
            "query": query,
            "cached_at": datetime.now(timezone.utc).isoformat(),
            "results": results,
        }
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    except Exception:
        pass


def _search_tavily(
    query: str,
    max_results: int,
    topic: str = "general",
) -> List[Dict[str, str]]:
    if not config.TAVILY_API_KEY:
        raise RuntimeError("TAVILY_API_KEY not configured")

    from tavily import TavilyClient  # lazy import

    client = TavilyClient(api_key=config.TAVILY_API_KEY)
    kwargs: Dict[str, Any] = {
        "query": query,
        "max_results": max_results,
        "search_depth": "basic",
    }
    if topic == "news":
        kwargs["topic"] = "news"
        kwargs["days"] = 365

    response = client.search(**kwargs)
    today = _today_iso()
    cleaned: List[Dict[str, str]] = []
    for item in response.get("results", []):
        url = (item.get("url") or "").strip()
        if not url.startswith(("http://", "https://")):
            continue
        cleaned.append(
            {
                "title": _clean_title(item.get("title") or "", url),
                "url": url,
                "snippet": _truncate(item.get("content") or ""),
                "accessed": today,
            }
        )
    return cleaned


def _search_ddgs(
    query: str,
    max_results: int,
    topic: str = "general",
    timelimit: Optional[str] = None,
) -> List[Dict[str, str]]:
    from ddgs import DDGS

    today = _today_iso()
    cleaned: List[Dict[str, str]] = []

    for attempt in range(2):
        try:
            with DDGS(timeout=8) as ddgs:
                if topic == "news":
                    raw_results = ddgs.news(
                        query,
                        timelimit=timelimit or "y",
                        max_results=max_results,
                    )
                    for item in raw_results or []:
                        url = (item.get("url") or item.get("href") or "").strip()
                        if not url.startswith(("http://", "https://")):
                            continue
                        date_prefix = f"[{item.get('date')}] " if item.get("date") else ""
                        snippet = _truncate(date_prefix + (item.get("body") or ""))
                        cleaned.append(
                            {
                                "title": _clean_title(item.get("title") or "", url),
                                "url": url,
                                "snippet": snippet,
                                "accessed": today,
                            }
                        )
                else:
                    raw_results = ddgs.text(
                        query,
                        timelimit=timelimit,
                        max_results=max_results,
                    )
                    for item in raw_results or []:
                        url = (item.get("href") or item.get("url") or "").strip()
                        if not url.startswith(("http://", "https://")):
                            continue
                        cleaned.append(
                            {
                                "title": _clean_title(item.get("title") or "", url),
                                "url": url,
                                "snippet": _truncate(item.get("body") or ""),
                                "accessed": today,
                            }
                        )
            if cleaned:
                return cleaned
        except Exception as exc:
            if attempt == 0:
                progress.log("search", f"ddgs retry for {query!r}: {exc}")
                time.sleep(1.0)
                continue
            return cleaned
        if attempt == 0:
            time.sleep(0.8)
    return cleaned


def search(
    query: str,
    max_results: int = config.MAX_SEARCH_RESULTS,
    topic: str = "general",
    timelimit: Optional[str] = None,
    use_cache: bool = True,
) -> List[Dict[str, str]]:
    """Search the web and return clean [{title, url, snippet, accessed}] dicts."""
    cache_file = _cache_path(query, max_results, topic, timelimit)
    if use_cache:
        cached = _read_cache(cache_file)
        if cached is not None:
            progress.log("search", f"{query!r} -> {len(cached)} results (cache)")
            return cached

    results: List[Dict[str, str]] = []
    if config.TAVILY_API_KEY:
        try:
            results = _search_tavily(query, max_results=max_results, topic=topic)
        except Exception:
            results = []

    if not results:
        results = _search_ddgs(
            query,
            max_results=max_results,
            topic=topic,
            timelimit=timelimit,
        )

    if results and use_cache:
        _write_cache(cache_file, query, results)

    progress.log("search", f"{query!r} -> {len(results)} results")
    return results


async def asearch(
    query: str,
    max_results: int = config.MAX_SEARCH_RESULTS,
    topic: str = "general",
    timelimit: Optional[str] = None,
    use_cache: bool = True,
) -> List[Dict[str, str]]:
    """Throttled async wrapper around synchronous search()."""
    async with _get_search_semaphore():
        return await asyncio.to_thread(
            search,
            query,
            max_results=max_results,
            topic=topic,
            timelimit=timelimit,
            use_cache=use_cache,
        )


async def search_many(
    queries: List[str],
    max_results: int = config.MAX_SEARCH_RESULTS,
    topic: str = "general",
    timelimit: Optional[str] = None,
    enrich_pages: bool = False,
    max_scrape_pages: int = config.MAX_SCRAPE_PAGES_PER_AGENT,
    wikipedia_company: Optional[str] = None,
) -> List[Dict[str, str]]:
    """Run multiple queries, optionally add Wikipedia + scrape full pages, and deduplicate by URL."""
    tasks = [
        asearch(q, max_results=max_results, topic=topic, timelimit=timelimit)
        for q in queries
    ]
    if wikipedia_company:
        tasks.insert(0, scraper.afetch_wikipedia_result(wikipedia_company))

    batches = await asyncio.gather(*tasks, return_exceptions=True)

    normalized_batches: List[List[Dict[str, str]]] = []
    for batch in batches:
        if isinstance(batch, Exception) or batch is None:
            continue
        items = [batch] if isinstance(batch, dict) else batch
        if isinstance(items, list) and items:
            normalized_batches.append(items)

    seen_urls: Set[str] = set()
    merged: List[Dict[str, str]] = []
    max_len = max((len(b) for b in normalized_batches), default=0)
    for idx in range(max_len):
        for batch in normalized_batches:
            if idx >= len(batch):
                continue
            item = batch[idx]
            url = (item.get("url") or "").strip()
            if not url or url in seen_urls:
                continue
            seen_urls.add(url)
            merged.append(item)

    if enrich_pages and merged:
        merged = await scraper.enrich_results(merged, max_pages=max_scrape_pages)

    return merged


def collect_urls(results: List[Dict[str, str]]) -> Set[str]:
    """Return the set of valid source URLs from search results."""
    return {item["url"].strip() for item in results if item.get("url")}


def format_results_for_prompt(
    results: List[Dict[str, str]],
    max_total_chars: int = config.MAX_PROMPT_SEARCH_CHARS,
) -> str:
    """Format search results (including scraped page text within token budget) for the LLM."""
    if not results:
        return "(No search results available.)"
    lines: List[str] = []
    used_chars = 0
    for idx, item in enumerate(results, start=1):
        header = (
            f"[{idx}] Title: {item.get('title', '')}\n"
            f"    URL: {item.get('url', '')}\n"
            f"    Accessed: {item.get('accessed', _today_iso())}\n"
            f"    Snippet: {item.get('snippet', '')}"
        )
        page_text = (item.get("page_text") or "").strip()
        if page_text and used_chars + len(header) < max_total_chars:
            remaining = max_total_chars - used_chars - len(header) - 25
            if remaining > 200:
                clipped = page_text[:remaining].rstrip()
                if len(page_text) > remaining:
                    clipped += "..."
                block = f"{header}\n    Page Content:\n{clipped}"
            else:
                block = header
        else:
            block = header
        lines.append(block)
        used_chars += len(block)
    return "\n\n".join(lines)
